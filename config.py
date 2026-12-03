"""
config.py — single place to change anything.
Updated for Kaggle T4 x2 (32GB VRAM total).
"""
import os
import torch

# ── Environment ───────────────────────────────────────────────────────────────
IS_KAGGLE = os.path.exists("/kaggle/working")
BASE_DIR  = "/kaggle/working" if IS_KAGGLE else os.path.dirname(os.path.abspath(__file__))

# ── Model ─────────────────────────────────────────────────────────────────────
# mistralai/… is gated (needs HF login + accepting the licence). Same weights, ungated:
#   export BASE_MODEL_ID=unsloth/mistral-7b-instruct-v0.2
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
ADAPTER_PATH  = os.path.join(BASE_DIR, "outputs", "mistral-chatdoctor-qlora")
# Used when ADAPTER_PATH doesn't exist locally — the published adapter on the HF Hub
HF_ADAPTER_ID = "xluffyDmonkey/mistral-chatdoctor-qlora"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_ID    = "lavita/ChatDoctor-HealthCareMagic-100k"
TEST_SET_PATH = os.path.join(BASE_DIR, "data", "test_set")

# ── Fine-tuning (T4 x2 settings) ─────────────────────────────────────────────
MAX_SEQ_LEN  = 1024   # T4 x2 can handle this comfortably
TRAIN_EPOCHS = 1      # ~3h on T4 x2 for 100k samples. Set to 2 if quota allows.
BATCH_SIZE   = 2      # Per device. 2 GPUs = 4 total. With grad_accum=4: effective=16
GRAD_ACCUM   = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO  = 0.03

# ── LoRA (r=16 because we have more VRAM) ────────────────────────────────────
LORA_R       = 16
LORA_ALPHA   = 32     # Always 2x r
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ── QLoRA (4-bit) ─────────────────────────────────────────────────────────────
# T4 supports fp16 only — NOT bf16
COMPUTE_DTYPE = torch.float16

# ── Modern RAG ────────────────────────────────────────────────────────────────
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"
CHROMA_DIR     = os.path.join(BASE_DIR, "data", "chroma_db")
KB_SIZE        = 5000   # Docs indexed in vector store
RETRIEVAL_K    = 6      # Retrieve 6, reranker picks best 3
RERANK_TOP_N   = 3

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_SAMPLES = 200    # override with: python evaluate.py --n 300
EVAL_SEED    = 42
OUTPUTS_DIR  = os.path.join(BASE_DIR, "outputs")
RESULTS_PATH = os.path.join(OUTPUTS_DIR, "comparison_results.csv")

# RAGAS judge LLM — any OpenAI-compatible endpoint (OpenAI, Groq, OpenRouter, Together …)
#   export RAGAS_API_KEY=...            (falls back to OPENAI_API_KEY)
#   export RAGAS_BASE_URL=https://api.groq.com/openai/v1   (omit for OpenAI)
#   export RAGAS_MODEL=llama-3.3-70b-versatile             (default gpt-4o-mini)
RAGAS_MODEL       = os.getenv("RAGAS_MODEL", "gpt-4o-mini")
RAGAS_BASE_URL    = os.getenv("RAGAS_BASE_URL") or None
RAGAS_API_KEY     = os.getenv("RAGAS_API_KEY") or os.getenv("OPENAI_API_KEY")
RAGAS_EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # local, so no embedding API needed
