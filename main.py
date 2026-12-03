"""
api/main.py — FastAPI server exposing all three approaches.

Endpoints:
  POST /generate              → single approach
  GET  /compare?question=     → all three side-by-side
  GET  /health                → liveness

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from rag_pipeline import MedicalQASystem

# ── Startup ───────────────────────────────────────────────────────────────────

systems: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    for approach in ("base", "finetuned", "rag"):
        print(f"Loading '{approach}' …")
        try:
            systems[approach] = MedicalQASystem(approach=approach)
            print(f"  ✓ '{approach}' ready.")
        except Exception as e:
            print(f"  ✗ '{approach}' failed: {e}")
    yield
    systems.clear()

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="QLoRA-RAG Medical QA",
    description=(
        "Three LLM configurations compared:\n"
        "- **base**: Mistral-7B, no changes\n"
        "- **finetuned**: QLoRA adapter on ChatDoctor-100k\n"
        "- **rag**: Fine-tuned + Hybrid BM25/Dense + BGE Reranker"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Schemas ───────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    question:       str = Field(..., min_length=5)
    approach:       Literal["base", "finetuned", "rag"] = "rag"
    max_new_tokens: Optional[int] = Field(256, ge=32, le=512)

class GenerateResponse(BaseModel):
    question:   str
    answer:     str
    approach:   str
    contexts:   list[str]
    latency_s:  float

class CompareResponse(BaseModel):
    question:  str
    results:   dict[str, str]
    latencies: dict[str, float]

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    import torch
    return {
        "status": "ok",
        "loaded": list(systems.keys()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if req.approach not in systems:
        raise HTTPException(status_code=503, detail=f"'{req.approach}' not loaded.")

    t0           = time.time()
    result       = systems[req.approach].answer(req.question)
    answer, ctx  = result if isinstance(result, tuple) else (result, [])

    return GenerateResponse(
        question=req.question,
        answer=answer,
        approach=req.approach,
        contexts=ctx,
        latency_s=round(time.time() - t0, 2),
    )

@app.get("/compare", response_model=CompareResponse)
def compare(question: str = Query(..., min_length=5)):
    if not systems:
        raise HTTPException(status_code=503, detail="No models loaded.")

    results, latencies = {}, {}
    for approach, system in systems.items():
        t0 = time.time()
        result = system.answer(question)
        results[approach]   = result[0] if isinstance(result, tuple) else result
        latencies[approach] = round(time.time() - t0, 2)

    return CompareResponse(question=question, results=results, latencies=latencies)
