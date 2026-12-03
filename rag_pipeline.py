"""
rag_pipeline.py — Three inference systems:

  Approach A │ base      │ Mistral-7B, no changes at all
  Approach B │ finetuned │ + QLoRA adapter (medical fine-tuning)
  Approach C │ rag       │ + Hybrid retrieval (BM25 + dense) + BGE reranker

Modern RAG stack:
  - BM25 (keyword search) + ChromaDB (semantic search) merged via EnsembleRetriever
  - BAAI/bge-reranker-base re-scores top candidates with cross-encoder
  - Final top 3 chunks passed to LLM as context
"""

import os
import gc
import torch
from typing import Literal
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# LangChain — RAG components
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

import sys
sys.path.append(os.path.dirname(__file__))
from config import (
    BASE_MODEL_ID, ADAPTER_PATH, DATASET_ID,
    COMPUTE_DTYPE, EMBED_MODEL, RERANKER_MODEL,
    CHROMA_DIR, KB_SIZE, RETRIEVAL_K, RERANK_TOP_N, HF_ADAPTER_ID,
)

SYSTEM_MSG = (
    "You are a helpful medical assistant. "
    "Listen to the patient's description and give an accurate, clear medical response."
)

ApproachType = Literal["base", "finetuned", "rag"]


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def _bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    )

def load_model(use_adapter: bool = False):
    print(f"Loading model {'+ adapter' if use_adapter else '(base)'} …")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"   # Better for inference

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=_bnb_config(),
        device_map="auto",
        torch_dtype=COMPUTE_DTYPE,
    )

    if use_adapter:
        # Prefer a locally trained adapter, else pull the published one from the Hub
        adapter = ADAPTER_PATH if os.path.exists(ADAPTER_PATH) else HF_ADAPTER_ID
        print(f"  Adapter: {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
        print("  ✓ Adapter merged.")

    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Modern RAG — build retrieval pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_retriever(rebuild: bool = False):
    """
    Builds a modern RAG retriever:

    Step 1 — Load ChatDoctor docs into both BM25 and ChromaDB
    Step 2 — EnsembleRetriever merges BM25 + dense results (Reciprocal Rank Fusion)
    Step 3 — BGE cross-encoder reranker picks best 3 from merged results

    Why hybrid:
      BM25 catches exact medical terms ("metformin", "HbA1c", "TAVI")
      Dense catches semantic meaning ("blood thinner" → "anticoagulant")
      Together they beat either alone.

    Why reranker:
      Cosine similarity scores query vs chunk independently.
      Cross-encoder reads query AND chunk together — much more accurate.
    """

    # Embeddings on CPU — keeps full GPU for the LLM
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # ── Load knowledge base docs ──────────────────────────────────────────────
    print(f"Loading {KB_SIZE} docs for knowledge base …")
    kb_data = load_dataset(DATASET_ID, split=f"train[:{KB_SIZE}]")

    all_docs = []
    for item in kb_data:
        patient = (item.get("input") or "").strip()
        doctor  = (item.get("output") or "").strip()
        if patient and doctor:
            all_docs.append(Document(
                page_content=f"Patient: {patient}\nDoctor: {doctor}",
                metadata={"source": "chatdoctor"},
            ))

    print(f"  {len(all_docs):,} docs loaded.")

    # ── ChromaDB (dense / semantic retriever) ─────────────────────────────────
    if os.path.exists(CHROMA_DIR) and not rebuild:
        print("Loading existing ChromaDB …")
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
    else:
        print("Building ChromaDB …")
        # Chunk documents for more precise dense retrieval
        splitter    = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
        chunks      = splitter.split_documents(all_docs)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
        )
        vectorstore.persist()
        print(f"  ✓ {len(chunks):,} chunks indexed in ChromaDB.")

    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})

    # ── BM25 (sparse / keyword retriever) ────────────────────────────────────
    # BM25 works on full docs (not chunks) — exact term matching
    print("Building BM25 index …")
    bm25_retriever   = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = RETRIEVAL_K
    print("  ✓ BM25 ready.")

    # ── Hybrid = BM25 + Dense merged with RRF ────────────────────────────────
    # weights=[0.5, 0.5] = trust both equally
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
    )

    # ── BGE Reranker — cross-encoder, reads (question, chunk) together ────────
    print("Loading BGE reranker …")
    reranker_model = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    compressor     = CrossEncoderReranker(model=reranker_model, top_n=RERANK_TOP_N)

    final_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=hybrid_retriever,
    )
    print("  ✓ Retriever ready: BM25 + Dense → Hybrid → BGE Reranker → top 3")

    return final_retriever


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def _generate(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy → reproducible benchmark numbers
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Public class
# ─────────────────────────────────────────────────────────────────────────────

class MedicalQASystem:
    """
    approach = 'base'      → vanilla Mistral, no retrieval
    approach = 'finetuned' → QLoRA adapter merged, no retrieval
    approach = 'rag'       → QLoRA adapter + hybrid retrieval + reranker
    """

    def __init__(self, approach: ApproachType = "rag"):
        self.approach    = approach
        use_adapter      = approach in ("finetuned", "rag")
        self.model, self.tokenizer = load_model(use_adapter=use_adapter)
        self.retriever   = build_retriever() if approach == "rag" else None

    def answer(self, question: str) -> tuple[str, list[str]]:
        """
        Returns (answer_text, retrieved_contexts).
        contexts is empty list for base and finetuned approaches.
        """
        if self.approach == "rag":
            return self._answer_with_rag(question)
        return self._answer_direct(question), []

    def _answer_direct(self, question: str) -> str:
        prompt = (
            f"<s>[INST] {SYSTEM_MSG}\n\n"
            f"Patient: {question} [/INST]"
        )
        return _generate(self.model, self.tokenizer, prompt)

    def _answer_with_rag(self, question: str) -> tuple[str, list[str]]:
        # Retrieve — BM25 + Dense → reranker → top 3
        docs     = self.retriever.invoke(question)
        contexts = [d.page_content for d in docs]
        context  = "\n\n---\n\n".join(contexts)

        prompt = (
            f"<s>[INST] {SYSTEM_MSG}\n\n"
            f"Here are similar past consultations for reference:\n\n"
            f"{context}\n\n"
            f"Now respond to this patient:\n"
            f"Patient: {question} [/INST]"
        )
        return _generate(self.model, self.tokenizer, prompt), contexts

    def __repr__(self):
        return f"MedicalQASystem(approach='{self.approach}')"
