"""
Gradio demo for Hugging Face Spaces — Mistral-7B + ChatDoctor QLoRA adapter (+ hybrid RAG).

Self-contained on purpose: a Space is its own repo, so this file doesn't import
the training/eval code. The pieces are the same as rag_pipeline.py:
  base       → Mistral-7B-Instruct-v0.2 (adapter switched off)
  finetuned  → + QLoRA adapter
  rag        → + BM25 & dense retrieval, fused with RRF, re-ranked by bge-reranker-base

Hardware:
  ZeroGPU (recommended) → model loads in bf16, a GPU is attached per request
  Any CUDA GPU          → model loads in 4-bit NF4 (fits a T4)
  CPU only              → the UI loads and explains it needs a GPU
"""

import os
import time
from threading import Thread

import gradio as gr
import torch

try:
    import spaces                       # present on ZeroGPU Spaces
    ZERO_GPU = True
except ImportError:
    ZERO_GPU = False

from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "unsloth/mistral-7b-instruct-v0.2")  # ungated copy of mistralai/…-v0.2
ADAPTER_ID    = os.getenv("ADAPTER_ID", "xluffyDmonkey/mistral-chatdoctor-qlora")
DATASET_ID    = "lavita/ChatDoctor-HealthCareMagic-100k"
KB_SIZE       = int(os.getenv("KB_SIZE", "5000"))
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL  = "BAAI/bge-reranker-base"
RETRIEVAL_K, RERANK_TOP_N = 6, 3
GITHUB_URL    = "https://github.com/Shahzaib30/QLora-Rag-Chatbot"

SYSTEM_MSG = (
    "You are a helpful medical assistant. "
    "Listen to the patient's description and give an accurate, clear medical response."
)

MODES = {
    "Fine-tuned (QLoRA)":       "finetuned",
    "Fine-tuned + RAG":         "rag",
    "Base Mistral-7B":          "base",
}

# ── Model ─────────────────────────────────────────────────────────────────────
HAS_GPU = ZERO_GPU or torch.cuda.is_available()
model = tokenizer = None

if HAS_GPU:
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    if ZERO_GPU:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16)
        base.to("cuda")
    else:
        from transformers import BitsAndBytesConfig
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, device_map="auto", torch_dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
            ),
        )
    # Not merged: one copy of the weights serves both "base" and "finetuned"
    # via model.disable_adapter().
    model = PeftModel.from_pretrained(base, ADAPTER_ID)
    model.eval()

# ── Retriever (CPU) ───────────────────────────────────────────────────────────
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

print(f"Building knowledge base from {KB_SIZE} consultations …")
kb_docs = [
    f"Patient: {(r['input'] or '').strip()}\nDoctor: {(r['output'] or '').strip()}"
    for r in load_dataset(DATASET_ID, split=f"train[:{KB_SIZE}]")
    if (r["input"] or "").strip() and (r["output"] or "").strip()
]
bm25     = BM25Okapi([d.lower().split() for d in kb_docs])
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
kb_emb   = embedder.encode(kb_docs, batch_size=64, convert_to_tensor=True,
                           normalize_embeddings=True, show_progress_bar=True)
reranker = CrossEncoder(RERANK_MODEL, device="cpu")
print("  ✓ retriever ready")


def retrieve(question: str) -> list[str]:
    """BM25 + dense → reciprocal-rank fusion → cross-encoder rerank → top 3."""
    bm25_top = torch.tensor(bm25.get_scores(question.lower().split())).topk(RETRIEVAL_K).indices.tolist()
    q_emb    = embedder.encode(question, convert_to_tensor=True, normalize_embeddings=True)
    dense_top = (kb_emb @ q_emb).topk(RETRIEVAL_K).indices.tolist()

    fused: dict[int, float] = {}
    for ranking in (bm25_top, dense_top):
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    candidates = sorted(fused, key=fused.get, reverse=True)

    scores = reranker.predict([(question, kb_docs[i]) for i in candidates])
    best   = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:RERANK_TOP_N]
    return [kb_docs[i] for i, _ in best]


def build_prompt(question: str, contexts: list[str]) -> str:
    if not contexts:
        return f"<s>[INST] {SYSTEM_MSG}\n\nPatient: {question} [/INST]"
    ctx = "\n\n---\n\n".join(contexts)
    return (
        f"<s>[INST] {SYSTEM_MSG}\n\n"
        f"Here are similar past consultations for reference:\n\n{ctx}\n\n"
        f"Now respond to this patient:\nPatient: {question} [/INST]"
    )


def format_contexts(contexts: list[str]) -> str:
    if not contexts:
        return "_No retrieval in this mode._"
    return "\n\n---\n\n".join(f"**#{i}**\n\n{c}" for i, c in enumerate(contexts, 1))


# ── Generation ────────────────────────────────────────────────────────────────
def _gpu(duration):
    return spaces.GPU(duration=duration) if ZERO_GPU else (lambda f: f)


def _inputs(prompt):
    # add_special_tokens=False: the prompt already starts with <s>
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)


GEN_KW = dict(do_sample=False, repetition_penalty=1.1)


@_gpu(120)
def stream_answer(question, mode_label, max_new_tokens):
    if not HAS_GPU:
        yield "⚠️ This Space is running on CPU. Mistral-7B needs a GPU — switch the Space to ZeroGPU or a T4.", ""
        return
    question = (question or "").strip()
    if len(question) < 5:
        yield "Please describe your symptoms in a sentence or two.", ""
        return

    mode     = MODES[mode_label]
    contexts = retrieve(question) if mode == "rag" else []
    ctx_md   = format_contexts(contexts)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs   = dict(**_inputs(build_prompt(question, contexts)), streamer=streamer,
                    max_new_tokens=int(max_new_tokens), pad_token_id=tokenizer.eos_token_id, **GEN_KW)

    def run():
        with torch.no_grad():
            if mode == "base":
                with model.disable_adapter():
                    model.generate(**kwargs)
            else:
                model.generate(**kwargs)

    Thread(target=run).start()
    text, t0 = "", time.time()
    for piece in streamer:
        text += piece
        yield text, ctx_md
    yield text + f"\n\n<sub>{mode_label} · {time.time() - t0:.1f}s</sub>", ctx_md


@_gpu(240)
def compare_all(question, max_new_tokens):
    if not HAS_GPU:
        msg = "⚠️ Needs a GPU (ZeroGPU or T4)."
        return msg, msg, msg, ""
    question = (question or "").strip()
    if len(question) < 5:
        msg = "Please describe your symptoms in a sentence or two."
        return msg, msg, msg, ""

    def gen(prompt, use_adapter):
        t0 = time.time()
        ids = _inputs(prompt)
        with torch.no_grad():
            if use_adapter:
                out = model.generate(**ids, max_new_tokens=int(max_new_tokens),
                                     pad_token_id=tokenizer.eos_token_id, **GEN_KW)
            else:
                with model.disable_adapter():
                    out = model.generate(**ids, max_new_tokens=int(max_new_tokens),
                                         pad_token_id=tokenizer.eos_token_id, **GEN_KW)
        text = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return f"{text}\n\n<sub>{time.time() - t0:.1f}s</sub>"

    contexts = retrieve(question)
    return (
        gen(build_prompt(question, []), use_adapter=False),
        gen(build_prompt(question, []), use_adapter=True),
        gen(build_prompt(question, contexts), use_adapter=True),
        format_contexts(contexts),
    )


# ── UI ────────────────────────────────────────────────────────────────────────
EXAMPLES = [
    "I've had a dull headache behind my eyes for 3 days, worse in the evening. I work on a computer all day. What could it be?",
    "My 4 year old has had a fever of 101F for two days and is eating less. Should I be worried?",
    "I get a burning feeling in my chest after meals, especially when I lie down at night.",
    "My fasting blood sugar came back 118 mg/dL. Does that mean I have diabetes?",
]

HEADER = f"""
# 🩺 Mistral-7B ChatDoctor — QLoRA + RAG

Mistral-7B-Instruct fine-tuned with **QLoRA** (4-bit, 0.58% of parameters trained) on real doctor–patient
conversations from ChatDoctor, plus an optional **hybrid RAG** layer (BM25 + dense retrieval → BGE reranker).

On held-out questions, the fine-tuned model scored **+39% ROUGE-L** and **+2% BERTScore** over the base model
and answered **32% faster**. Full metrics and code: [GitHub]({GITHUB_URL}) · adapter:
[{ADAPTER_ID}](https://huggingface.co/{ADAPTER_ID})

> ⚠️ Research demo, **not medical advice**. Talk to a qualified clinician about real symptoms.
"""

with gr.Blocks(title="ChatDoctor QLoRA + RAG") as demo:
    gr.Markdown(HEADER)
    max_tokens = gr.Slider(64, 512, value=256, step=32, label="Max new tokens")

    with gr.Tab("Ask"):
        with gr.Row():
            with gr.Column(scale=3):
                q = gr.Textbox(label="Describe your symptoms", lines=4,
                               placeholder="e.g. I've had a sore throat and mild fever for two days …")
            with gr.Column(scale=1):
                mode = gr.Radio(list(MODES), value="Fine-tuned (QLoRA)", label="Model")
                ask = gr.Button("Ask", variant="primary")
        answer = gr.Markdown(label="Answer")
        with gr.Accordion("Retrieved consultations (RAG mode)", open=False):
            ctx = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=q)
        ask.click(stream_answer, [q, mode, max_tokens], [answer, ctx])
        q.submit(stream_answer, [q, mode, max_tokens], [answer, ctx])

    with gr.Tab("Compare all three"):
        cq = gr.Textbox(label="Describe your symptoms", lines=3)
        go = gr.Button("Run all three", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Base Mistral-7B")
                a_base = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Fine-tuned (QLoRA)")
                a_ft = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Fine-tuned + RAG")
                a_rag = gr.Markdown()
        with gr.Accordion("Retrieved consultations", open=False):
            c_ctx = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=cq)
        go.click(compare_all, [cq, max_tokens], [a_base, a_ft, a_rag, c_ctx])

if __name__ == "__main__":
    demo.queue().launch()
