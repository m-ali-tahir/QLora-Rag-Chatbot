# =============================================================================
# QLoRA Fine-tuning + Modern RAG — Mistral-7B on ChatDoctor-100k
# Kaggle T4 x2 GPU notebook
#
# BEFORE RUNNING:
#   Settings → Accelerator → GPU T4 x2
#   Settings → Internet    → On
#
# HOW TO USE:
#   Each block between # ══ CELL N ══ goes into one Kaggle notebook cell.
#   Run them in order. After Cell 1, restart the kernel before continuing.
# =============================================================================


# ══ CELL 1 — Install packages ════════════════════════════════════════════════
# Run this first, then Kernel → Restart, then continue from Cell 2.

import subprocess
pkgs = [
    "transformers>=4.40.0",
    "peft>=0.10.0",
    "bitsandbytes>=0.43.0",
    "trl>=0.8.6",
    "datasets>=2.18.0",
    "accelerate>=0.29.0",
    "einops>=0.7.0",
    "langchain>=0.1.16",
    "langchain-community>=0.0.38",
    "chromadb>=0.4.24",
    "sentence-transformers>=2.7.0",
    "rank-bm25>=0.2.2",
    "rouge-score>=0.1.2",
    "bert-score>=0.3.13",
    "ragas>=0.1.7",
]
subprocess.run(["pip", "install", "-q"] + pkgs, check=True)
print("✓ Done — now go to Kernel → Restart & Run All (or restart and run Cell 2 onwards)")


# ══ CELL 2 — Imports + Config ═════════════════════════════════════════════════

import os, gc, json, time, torch
import pandas as pd
from datasets import load_dataset, load_from_disk, Dataset

# ── Sanity check GPUs ─────────────────────────────────────────────────────────
n_gpus = torch.cuda.device_count()
for i in range(n_gpus):
    name  = torch.cuda.get_device_name(i)
    vram  = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f"GPU {i}: {name} — {vram:.1f} GB")
print(f"Total GPUs: {n_gpus}")

# ── Paths ─────────────────────────────────────────────────────────────────────
W            = "/kaggle/working"
ADAPTER_PATH = f"{W}/mistral-chatdoctor-qlora"
TEST_PATH    = f"{W}/test_set"
CHROMA_DIR   = f"{W}/chroma_db"
RESULTS_PATH = f"{W}/comparison_results.csv"
os.makedirs(f"{W}/outputs", exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
MODEL_ID      = "mistralai/Mistral-7B-Instruct-v0.2"
DATASET_ID    = "lavita/ChatDoctor-HealthCareMagic-100k"
MAX_SEQ_LEN   = 1024    # T4 x2 handles this
BATCH_SIZE    = 2       # Per device. 2 GPUs → 4 total. Effective = 4×4 = 16
GRAD_ACCUM    = 4
EPOCHS        = 1       # ~3h on T4 x2. Set to 2 if you have time.
LR            = 2e-4
LORA_R        = 16      # r=16 because we have more VRAM
LORA_ALPHA    = 32      # Always 2x r
KB_SIZE       = 5000    # Docs for RAG knowledge base
EVAL_N        = 50      # Questions to score per approach
SYSTEM_MSG    = (
    "You are a helpful medical assistant. "
    "Listen to the patient's description and give an accurate, clear medical response."
)

print("\n✓ Config set.")


# ══ CELL 3 — Prompt formatter ═════════════════════════════════════════════════

def format_prompt(example):
    """
    ChatDoctor format → Mistral [INST] template.

    ChatDoctor fields:
      instruction: "If you are a doctor..." (we replace with our system msg)
      input:  patient's message
      output: doctor's response
    """
    patient = (example.get("input") or "").strip()
    doctor  = (example.get("output") or "").strip()

    if not patient or not doctor:
        return {"text": ""}

    text = (
        f"<s>[INST] {SYSTEM_MSG}\n\n"
        f"Patient: {patient} [/INST] "
        f"{doctor} </s>"
    )
    return {"text": text}

# Quick test
sample = {"input": "I have a headache and fever.", "output": "These symptoms suggest a viral infection. Rest and hydrate."}
print(format_prompt(sample)["text"])


# ══ CELL 4 — Fine-tuning ══════════════════════════════════════════════════════
# This is the big one. ~3h on T4 x2 for 1 epoch on 100k samples.
# Go do something else while this runs.

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ── 4-bit config ──────────────────────────────────────────────────────────────
# IMPORTANT: fp16 for T4 — T4 does NOT support bf16 (that's for A100/RTX3090+)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,   # Nested quant — saves extra ~400MB
    bnb_4bit_quant_type="nf4",        # NormalFloat4 — best quality for neural weights
    bnb_4bit_compute_dtype=torch.float16,
)

# ── Load tokenizer + model ────────────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"   # Required for SFT training

print("Loading model in 4-bit …")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",          # Splits automatically across both T4s
    torch_dtype=torch.float16,
)
model.config.use_cache      = False
model.config.pretraining_tp = 1
model = prepare_model_for_kbit_training(model)

# ── LoRA adapter ──────────────────────────────────────────────────────────────
# r=16: more expressive than r=8, possible because T4 x2 has headroom
lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Expected output: trainable ~0.2% of total params

# ── Dataset ───────────────────────────────────────────────────────────────────
print("\nLoading ChatDoctor-100k …")
raw     = load_dataset(DATASET_ID, split="train")
dataset = raw.map(format_prompt, remove_columns=raw.column_names)
dataset = dataset.filter(lambda x: len(x["text"]) > 80)  # Remove empty/bad rows

splits   = dataset.train_test_split(test_size=0.1, seed=42)
train_ds = splits["train"]
test_ds  = splits["test"]
test_ds.save_to_disk(TEST_PATH)
print(f"Train: {len(train_ds):,}  |  Test (saved): {len(test_ds):,}")

# ── Train ─────────────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=ADAPTER_PATH,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,   # 2 per GPU
    gradient_accumulation_steps=GRAD_ACCUM,   # effective batch = 16
    gradient_checkpointing=True,
    optim="paged_adamw_32bit",
    learning_rate=LR,
    fp16=True,              # ← fp16 for T4, NOT bf16
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=50,
    save_strategy="epoch",
    evaluation_strategy="no",
    report_to="none",
    dataloader_num_workers=2,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    tokenizer=tokenizer,
    args=training_args,
    packing=False,
)

print("\nTraining started. This will take ~3h. Check back later.\n")
trainer.train()

trainer.model.save_pretrained(ADAPTER_PATH)
tokenizer.save_pretrained(ADAPTER_PATH)
print(f"\n✓ Adapter saved to {ADAPTER_PATH}")

# Free training memory
del model, trainer
gc.collect()
torch.cuda.empty_cache()


# ══ CELL 5 — Build Modern RAG pipeline ═══════════════════════════════════════
# Hybrid retriever: BM25 (keyword) + ChromaDB (semantic) → BGE Reranker

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# ── Build knowledge base from ChatDoctor data ─────────────────────────────────
print(f"Loading {KB_SIZE} docs for knowledge base …")
kb_raw  = load_dataset(DATASET_ID, split=f"train[:{KB_SIZE}]")
all_docs = []
for item in kb_raw:
    patient = (item.get("input") or "").strip()
    doctor  = (item.get("output") or "").strip()
    if patient and doctor:
        all_docs.append(Document(
            page_content=f"Patient: {patient}\nDoctor: {doctor}",
            metadata={"source": "chatdoctor"},
        ))
print(f"  {len(all_docs):,} docs ready.")

# ── Embeddings on CPU (keep GPU fully for LLM) ───────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

# ── ChromaDB — dense / semantic retrieval ────────────────────────────────────
# Chunk docs so dense search finds more precise matches
print("Building ChromaDB …")
splitter  = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks    = splitter.split_documents(all_docs)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
)
vectorstore.persist()
print(f"  ✓ {len(chunks):,} chunks indexed (dense).")

# ── BM25 — keyword / sparse retrieval ────────────────────────────────────────
# BM25 uses full docs — catches exact medical terms ("metformin", "HbA1c")
# Dense misses these because it averages meaning
print("Building BM25 index …")
bm25_retriever   = BM25Retriever.from_documents(all_docs)
bm25_retriever.k = 6
print("  ✓ BM25 ready (keyword search).")

# ── Hybrid = BM25 + Dense merged with Reciprocal Rank Fusion ─────────────────
dense_retriever  = vectorstore.as_retriever(search_kwargs={"k": 6})
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.5, 0.5],   # Trust both equally
)

# ── BGE Reranker — cross-encoder, reads (question + chunk) together ──────────
# Much more accurate than cosine similarity
# Cosine: embeds question alone, embeds chunk alone, measures distance
# Reranker: reads BOTH together, understands actual relevance
print("Loading BGE reranker …")
reranker_model  = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
compressor      = CrossEncoderReranker(model=reranker_model, top_n=3)
final_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=hybrid_retriever,
)
print("  ✓ Final pipeline: BM25 + Dense → Hybrid → BGE Reranker → top 3")

# ── Quick retrieval test ──────────────────────────────────────────────────────
test_q = "I have been having chest pain and shortness of breath."
test_docs = final_retriever.get_relevant_documents(test_q)
print(f"\nTest retrieval for: '{test_q}'")
for i, d in enumerate(test_docs):
    print(f"  [{i+1}] {d.page_content[:120]} …")


# ══ CELL 6 — Inference helpers ════════════════════════════════════════════════

from peft import PeftModel

def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.ipc_collect()

def load_inference_model(use_adapter=False):
    """Load Mistral-7B in 4-bit, optionally merge LoRA adapter."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token    = tok.eos_token
    tok.padding_side = "left"

    m = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    if use_adapter:
        m = PeftModel.from_pretrained(m, ADAPTER_PATH)
        m = m.merge_and_unload()   # Merge for faster inference
        print("  Adapter merged.")
    m.eval()
    return m, tok

def generate(m, tok, prompt, max_new_tokens=256):
    """Run generation, return only the new tokens."""
    inputs = tok(prompt, return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()

# Three answer functions — one per approach

def answer_base(m, tok, question):
    """Approach A — no fine-tuning, no retrieval."""
    prompt = f"<s>[INST] {SYSTEM_MSG}\n\nPatient: {question} [/INST]"
    return generate(m, tok, prompt), []

def answer_finetuned(m, tok, question):
    """Approach B — fine-tuned, no retrieval."""
    prompt = f"<s>[INST] {SYSTEM_MSG}\n\nPatient: {question} [/INST]"
    return generate(m, tok, prompt), []

def answer_rag(m, tok, question, retriever):
    """Approach C — fine-tuned + hybrid retrieval + reranker."""
    docs     = retriever.get_relevant_documents(question)
    contexts = [d.page_content for d in docs]
    context  = "\n\n---\n\n".join(contexts)
    prompt   = (
        f"<s>[INST] {SYSTEM_MSG}\n\n"
        f"Here are similar past consultations for reference:\n\n"
        f"{context}\n\n"
        f"Now respond to this patient:\n"
        f"Patient: {question} [/INST]"
    )
    return generate(m, tok, prompt), contexts

# ── Quick sanity check ────────────────────────────────────────────────────────
print("Quick test with fine-tuned model …")
m_test, tok_test = load_inference_model(use_adapter=True)
ans, _ = answer_finetuned(m_test, tok_test, "I have a persistent cough and mild fever for 3 days.")
print(f"Q: I have a persistent cough and mild fever for 3 days.")
print(f"A: {ans}")
del m_test, tok_test; free_gpu()


# ══ CELL 7 — Evaluate all three approaches ════════════════════════════════════

from rouge_score import rouge_scorer as rouge_lib
from bert_score  import score as bscore

def parse_sample(s):
    """Extract original question + reference answer from formatted text."""
    text = s.get("text", "")
    try:
        q = text.split("[/INST]")[0].split("Patient:")[-1].strip()
        a = text.split("[/INST]")[1].replace("</s>","").strip()
        return q, a
    except Exception:
        return s.get("input",""), s.get("output","")

def evaluate(infer_fn):
    """
    Run infer_fn on EVAL_N test questions.
    Returns metrics dict + raw data for RAGAS.
    """
    scorer = rouge_lib.RougeScorer(["rougeL"], use_stemmer=True)
    preds, refs, ctxs, lats = [], [], [], []

    for i, s in enumerate(test_samples[:EVAL_N]):
        q, ref = parse_sample(s)
        if not q or not ref:
            continue
        t0 = time.time()
        result = infer_fn(q)
        lats.append(time.time() - t0)
        pred, ctx = result
        preds.append(pred); refs.append(ref); ctxs.append(ctx if ctx else [""])
        if (i+1) % 10 == 0:
            print(f"    [{i+1}/{EVAL_N}] {lats[-1]:.1f}s")

    rouge = sum(scorer.score(r,p)["rougeL"].fmeasure for r,p in zip(refs,preds)) / len(preds)
    _, _, bf1 = bscore(preds, refs, lang="en", device="cuda", verbose=False)

    return {
        "rouge_l":       round(rouge, 4),
        "bert_f1":       round(bf1.mean().item(), 4),
        "avg_latency_s": round(sum(lats)/len(lats), 2),
        "n":             len(preds),
        "_preds": preds, "_refs": refs, "_ctxs": ctxs,
        "_qs": [parse_sample(s)[0] for s in test_samples[:EVAL_N]],
    }

test_samples = list(load_from_disk(TEST_PATH))
results = {}

# ── Approach A: Base ──────────────────────────────────────────────────────────
print("\n" + "="*50 + "\n  APPROACH A — BASE\n" + "="*50)
m, tok = load_inference_model(use_adapter=False)
results["base"] = evaluate(lambda q: answer_base(m, tok, q))
print({k:v for k,v in results["base"].items() if not k.startswith("_")})
del m, tok; free_gpu()

# ── Approach B: Fine-tuned ────────────────────────────────────────────────────
print("\n" + "="*50 + "\n  APPROACH B — FINE-TUNED\n" + "="*50)
m, tok = load_inference_model(use_adapter=True)
results["finetuned"] = evaluate(lambda q: answer_finetuned(m, tok, q))
print({k:v for k,v in results["finetuned"].items() if not k.startswith("_")})
del m, tok; free_gpu()

# ── Approach C: Fine-tuned + Modern RAG ──────────────────────────────────────
print("\n" + "="*50 + "\n  APPROACH C — FINE-TUNED + RAG\n" + "="*50)
m, tok = load_inference_model(use_adapter=True)
results["rag"] = evaluate(lambda q: answer_rag(m, tok, q, final_retriever))
print({k:v for k,v in results["rag"].items() if not k.startswith("_")})
del m, tok; free_gpu()


# ══ CELL 8 — RAGAS evaluation (RAG approach only) ════════════════════════════
# RAGAS measures WHERE your pipeline succeeds/fails:
#   Faithfulness:      Is the answer grounded in retrieved docs?
#   Answer Relevancy:  Does the answer address what was asked?
#   Context Precision: Are the retrieved chunks actually relevant?

from ragas import evaluate as ragas_evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

print("Running RAGAS on RAG approach …")
rag_data    = results["rag"]
ragas_input = Dataset.from_dict({
    "question":     rag_data["_qs"],
    "answer":       rag_data["_preds"],
    "contexts":     rag_data["_ctxs"],
    "ground_truth": rag_data["_refs"],
})

ragas_result = ragas_evaluate(
    ragas_input,
    metrics=[faithfulness, answer_relevancy, context_precision],
)

ragas_scores = {
    "faithfulness":      round(ragas_result["faithfulness"], 4),
    "answer_relevancy":  round(ragas_result["answer_relevancy"], 4),
    "context_precision": round(ragas_result["context_precision"], 4),
}
print(f"RAGAS scores: {ragas_scores}")


# ══ CELL 9 — Save results + display ══════════════════════════════════════════

# Clean results (remove raw data)
clean = {
    approach: {k:v for k,v in m.items() if not k.startswith("_")}
    for approach, m in results.items()
}

df = pd.DataFrame(clean).T
df.index.name = "approach"
df.to_csv(RESULTS_PATH)

all_results = {"comparison": clean, "ragas": ragas_scores}
with open(f"{W}/comparison_results.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\n" + "="*55)
print("  FINAL RESULTS")
print("="*55)
print(df.to_string())

print("\n  RAGAS (RAG approach — tells you why it works):")
for metric, score in ragas_scores.items():
    bar = "█" * int(score * 20)
    print(f"  {metric:<22} {score:.4f}  {bar}")

print(f"\n  Best ROUGE-L   → {df['rouge_l'].idxmax()}")
print(f"  Best BERTScore → {df['bert_f1'].idxmax()}")
print(f"\n✓ All results saved to /kaggle/working/")
print("  Download comparison_results.csv and paste numbers into your README.")
