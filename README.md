<div align="center">

# 🩺 QLoRA vs RAG for Medical Q&A on Mistral-7B

**Does fine-tuning or retrieval make a 7B model a better doctor?** I trained a QLoRA adapter for
Mistral-7B on real doctor–patient conversations, built a hybrid RAG pipeline on top of it, and
benchmarked all three setups on the same held-out questions.

[![Model on HF](https://img.shields.io/badge/🤗%20Model-mistral--chatdoctor--qlora-yellow)](https://huggingface.co/xluffyDmonkey/mistral-chatdoctor-qlora)
[![Demo](https://img.shields.io/badge/🤗%20Spaces-Live%20demo-blue)](https://huggingface.co/spaces/xluffyDmonkey/chatdoctor-qlora-rag)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-QLoRA%204--bit-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

</div>

## Results at a glance

| | Base Mistral-7B | **QLoRA fine-tuned** | Fine-tuned + RAG |
|---|---:|---:|---:|
| ROUGE-L ↑ | 0.1351 | **0.1876** (+38.9%) | 0.1406 (+4.1%) |
| BERTScore F1 ↑ | 0.8346 | **0.8517** (+2.0%) | 0.8358 (+0.1%) |
| Avg latency ↓ | 16.3 s | **11.1 s** (−32%) | 12.1 s (−26%) |

<sub>Percentages are relative to the base model. 50 held-out questions, 4-bit inference on a Kaggle T4.
A 200-question rerun with RAGAS and confidence intervals is in progress (see [Evaluation](#evaluation)).</sub>

![Evaluation results](assets/results_chart.png)

**Key findings**

- **Fine-tuning won on every metric.** Training just **0.58% of the parameters** (41.9M of 7.2B) on about 20k
  conversations raised ROUGE-L by 39% and made answers faster, because the model learned to reply in a
  doctor's short, direct style instead of rambling.
- **RAG made the fine-tuned model worse** (ROUGE-L 0.188 → 0.141). Retrieved consultations pulled the
  answers back toward generic phrasing and away from the style of the reference answers. [Why RAG lost](#why-rag-underperformed) goes into more detail.
- **Cheap training:** one epoch on free Kaggle GPUs in about 5 hours, with no paid compute.

## Architecture

```mermaid
flowchart LR
    Q([Patient question]) --> A & B & R

    subgraph A[A · Base]
        M1[Mistral-7B-Instruct<br/>4-bit NF4]
    end
    subgraph B[B · QLoRA fine-tuned]
        M2[Mistral-7B + LoRA adapter<br/>r=16 · α=32 · all proj layers]
    end
    subgraph R[C · Fine-tuned + hybrid RAG]
        direction TB
        BM[BM25<br/>keyword] --> F[Ensemble<br/>RRF fusion]
        DN[MiniLM + ChromaDB<br/>dense] --> F
        F -->|top 6| RR[BGE reranker<br/>cross-encoder]
        RR -->|top 3 consultations| M3[Mistral-7B + LoRA]
    end

    A & B & R --> E{{ROUGE-L · BERTScore · latency · RAGAS}}
```

## Training

![Training loss](assets/training_loss.png)

| Setting | Value |
|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.2` (via Unsloth 4-bit) |
| Dataset | [`lavita/ChatDoctor-HealthCareMagic-100k`](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k), 20,187 training conversations |
| Method | QLoRA: 4-bit NF4 base with double quantization, fp16 compute (T4 has no bf16) |
| LoRA | r = 16, α = 32, dropout 0.05 on `q/k/v/o_proj` and `gate/up/down_proj` |
| Trainable params | **41.9M / 7.24B (0.58%)** |
| Batch | 2 per device × 4 grad-accum = **8 effective**, 2,524 steps, 1 epoch |
| Optimiser | lr 2e-4, 3% warmup |
| Hardware | Kaggle T4, about 5 h |
| Loss | **2.61 → 1.81** (5-step moving average) |

The adapter is published at
[`xluffyDmonkey/mistral-chatdoctor-qlora`](https://huggingface.co/xluffyDmonkey/mistral-chatdoctor-qlora),
and the code here loads it automatically when there is no local adapter.

## Evaluation

`evaluate.py` runs all three approaches on **the same held-out questions** and records:

| Metric | Applies to | What it tells you |
|---|---|---|
| ROUGE-L | all | Word overlap with the real doctor's answer |
| BERTScore F1 | all | Semantic similarity to the real answer |
| Latency (mean / p50 / p95) | all | Cost of each approach |
| RAGAS answer relevancy | all | Whether the answer addresses the question (LLM-judged) |
| RAGAS faithfulness | RAG | Whether the answer is grounded in the retrieved docs |
| RAGAS context precision | RAG | Whether the retriever brought back useful consultations |

To keep the evaluation fair:
- **No leakage:** test questions that also appear in the RAG knowledge base are excluded, so RAG can't simply retrieve the answer it is graded against.
- **Greedy decoding** and a fixed seed, so the numbers can be reproduced.
- **95% bootstrap confidence intervals** for ROUGE-L and BERTScore, so you can see whether a gap is real.
- **Resumable:** predictions are written to disk as they're generated, so a Kaggle timeout doesn't lose the run.

### Why RAG underperformed

1. **Style mismatch.** ChatDoctor answers are short and conversational. With three retrieved consultations
   in the prompt, the model blends them into a longer, more generic reply, and reference-based metrics penalise that.
2. **Small knowledge base.** Only 5k consultations are indexed, with a 384-dim MiniLM embedder, so for many
   questions the "similar" cases aren't actually similar.
3. **The fine-tuned model already knows the domain.** RAG helps most when a model lacks facts. Here the
   adapter had already absorbed the distribution, so retrieval mostly added noise.

The RAGAS context-precision score will show how much of this comes from retrieval quality and how much from generation.

### Limitations

- ROUGE and BERTScore measure similarity to one doctor's answer, not medical correctness. A clinically
  better answer phrased differently scores lower.
- The published results use 50 questions. The 200-question rerun adds RAGAS and confidence intervals.
- One epoch on a 20k subset; the full 100k set and a second epoch are untested.
- **Not for clinical use.**

## Quickstart

```bash
git clone https://github.com/m-ali-tahir/QLora-Rag-Chatbot.git && cd QLora-Rag-Chatbot
pip install -r requirements.txt
```

**Use the adapter directly**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

base_id = "mistralai/Mistral-7B-Instruct-v0.2"
tok   = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16),
)
model = PeftModel.from_pretrained(model, "xluffyDmonkey/mistral-chatdoctor-qlora")

prompt = ("<s>[INST] You are a helpful medical assistant. Listen to the patient's description "
          "and give an accurate, clear medical response.\n\nPatient: I've had heartburn after "
          "every meal for a week. [/INST]")
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
print(tok.decode(model.generate(**ids, max_new_tokens=256)[0][ids.input_ids.shape[1]:],
                 skip_special_tokens=True))
```

**Run the benchmark** (GPU for generation; scoring works on CPU)

```bash
export RAGAS_API_KEY=sk-...        # judge LLM, gpt-4o-mini by default (~$0.50 for 200 questions)
python evaluate.py --n 200         # writes outputs/comparison_results.{csv,json} + per_sample_scores.csv
python plot_results.py             # regenerates the charts in assets/
```

You can use any OpenAI-compatible judge, such as Groq's free tier:
`RAGAS_BASE_URL=https://api.groq.com/openai/v1 RAGAS_MODEL=llama-3.3-70b-versatile`.

**Serve the API**

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
|---|---|
| `POST /generate` | One approach (`base`, `finetuned` or `rag`) for one question |
| `GET /compare?question=…` | All three side by side with latencies |
| `GET /health` | Which approaches are loaded, plus the active GPU |

**Gradio demo:** [`space/`](space/) holds a self-contained Hugging Face Space (ZeroGPU or T4) with
an *Ask* tab and a *Compare all three* tab.

## Project structure

```text
config.py          all settings: model ids, LoRA, RAG, eval, RAGAS judge
finetune.py        QLoRA fine-tuning entry point
kaggle_train.py    end-to-end Kaggle notebook script (train → index → evaluate)
rag_pipeline.py    MedicalQASystem: base / finetuned / rag inference
evaluate.py        benchmark: ROUGE-L, BERTScore, latency, RAGAS, bootstrap CIs
plot_results.py    regenerates the README charts from results files
main.py            FastAPI server
space/             Gradio app for Hugging Face Spaces
assets/            results (csv/json), charts, training loss log
```

## Tech stack

PyTorch · Transformers · PEFT / QLoRA · bitsandbytes · TRL · Unsloth · LangChain · ChromaDB ·
rank-bm25 · sentence-transformers · BGE reranker · RAGAS · BERTScore · FastAPI · Gradio

---

## Contributors

m-ali-tahir

Shahzaib30 

---

<sub>⚠️ This is a research project. Model outputs are not medical advice.</sub>
