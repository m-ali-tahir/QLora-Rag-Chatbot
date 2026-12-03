"""
evaluate.py — Benchmarks all three approaches on the same held-out questions.

Metrics
  All three  → ROUGE-L, BERTScore F1 (with 95% bootstrap CIs), latency (mean/p50/p95),
               answer length, RAGAS answer relevancy
  RAG only   → RAGAS faithfulness + context precision

Two phases, so a crashed Kaggle session never loses work:
  1. Generate  — needs a GPU. Predictions are appended to outputs/predictions_<approach>.jsonl
                 and the run resumes where it stopped.
  2. Score     — CPU is fine. Reads the saved predictions and writes the results files.

Run:
    python evaluate.py                     # generate + score, 200 questions
    python evaluate.py --n 300             # more questions
    python evaluate.py --score-only        # rescore saved predictions (no GPU)
    python evaluate.py --skip-ragas        # no judge LLM / API key available

RAGAS needs a judge LLM. Set RAGAS_API_KEY (or OPENAI_API_KEY); see config.py for
pointing it at Groq / OpenRouter / any OpenAI-compatible endpoint.
"""

import os
import gc
import sys
import json
import time
import random
import argparse

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATASET_ID, TEST_SET_PATH, KB_SIZE, OUTPUTS_DIR, RESULTS_PATH,
    EVAL_SAMPLES, EVAL_SEED,
    RAGAS_MODEL, RAGAS_BASE_URL, RAGAS_API_KEY, RAGAS_EMBED_MODEL,
)

APPROACHES = ["base", "finetuned", "rag"]


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def parse_sample(sample: dict) -> tuple[str, str]:
    """Pull question + reference answer out of a formatted sample."""
    text = sample.get("text", "")
    try:
        # "<s>[INST] ...Patient: {q} [/INST] {a} </s>"
        question  = text.split("[/INST]")[0].split("Patient:")[-1].strip()
        reference = text.split("[/INST]")[1].replace("</s>", "").strip()
        return question, reference
    except Exception:
        return sample.get("input", ""), sample.get("output", "")


def load_test_set():
    """Load the saved held-out split, or rebuild it exactly as the training run did."""
    from datasets import load_dataset, load_from_disk

    if os.path.exists(TEST_SET_PATH):
        return list(load_from_disk(TEST_SET_PATH))

    print("Test set not on disk — rebuilding the 10% held-out split (seed 42) …")
    from rag_pipeline import SYSTEM_MSG

    def fmt(ex):
        p, d = (ex.get("input") or "").strip(), (ex.get("output") or "").strip()
        if not p or not d:
            return {"text": ""}
        return {"text": f"<s>[INST] {SYSTEM_MSG}\n\nPatient: {p} [/INST] {d} </s>"}

    raw = load_dataset(DATASET_ID, split="train")
    ds  = raw.map(fmt, remove_columns=raw.column_names).filter(lambda x: len(x["text"]) > 80)
    test = ds.train_test_split(test_size=0.1, seed=42)["test"]
    os.makedirs(os.path.dirname(TEST_SET_PATH), exist_ok=True)
    test.save_to_disk(TEST_SET_PATH)
    return list(test)


def pick_questions(n: int, seed: int) -> list[dict]:
    """
    Same n questions for every approach. Questions that also sit in the RAG
    knowledge base are dropped — otherwise RAG could retrieve the exact answer
    it is being graded against.
    """
    from datasets import load_dataset

    kb_questions = {
        (r.get("input") or "").strip()
        for r in load_dataset(DATASET_ID, split=f"train[:{KB_SIZE}]")
    }

    pool = []
    for s in load_test_set():
        q, ref = parse_sample(s)
        if q and ref and q not in kb_questions:
            pool.append({"question": q, "reference": ref})

    random.Random(seed).shuffle(pool)
    picked = pool[:n]
    for i, item in enumerate(picked):
        item["id"] = i
    print(f"Eval pool: {len(pool):,} leak-free questions → using {len(picked)}.")
    return picked


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — generation (GPU)
# ─────────────────────────────────────────────────────────────────────────────

def pred_path(approach: str) -> str:
    return os.path.join(OUTPUTS_DIR, f"predictions_{approach}.jsonl")


def load_preds(approach: str) -> dict[int, dict]:
    path = pred_path(approach)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}


def generate(approach: str, questions: list[dict]):
    import torch
    from rag_pipeline import MedicalQASystem

    done = load_preds(approach)
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"  {approach}: all {len(questions)} predictions already saved.")
        return

    print(f"  {approach}: {len(done)} saved, generating {len(todo)} …")
    system = MedicalQASystem(approach=approach)
    torch.manual_seed(EVAL_SEED)

    with open(pred_path(approach), "a") as f:
        for i, item in enumerate(todo, 1):
            t0 = time.time()
            answer, contexts = system.answer(item["question"])
            row = {**item, "prediction": answer, "contexts": contexts,
                   "latency_s": round(time.time() - t0, 3)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"    [{i}/{len(todo)}] {row['latency_s']:.1f}s")

    del system
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — scoring (CPU ok)
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(values, n_boot: int = 2000, seed: int = EVAL_SEED) -> tuple[float, float]:
    rng   = np.random.default_rng(seed)
    arr   = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def reference_metrics(rows: list[dict]) -> pd.DataFrame:
    """Per-sample ROUGE-L + BERTScore F1."""
    import torch
    from rouge_score import rouge_scorer as rouge_lib
    from bert_score import score as bert_score_fn

    preds = [r["prediction"] for r in rows]
    refs  = [r["reference"]  for r in rows]

    scorer = rouge_lib.RougeScorer(["rougeL"], use_stemmer=True)
    rouge  = [scorer.score(ref, p)["rougeL"].fmeasure for ref, p in zip(refs, preds)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, f1 = bert_score_fn(preds, refs, lang="en", device=device, verbose=False)

    return pd.DataFrame({
        "id":          [r["id"] for r in rows],
        "rouge_l":     rouge,
        "bert_f1":     f1.tolist(),
        "latency_s":   [r["latency_s"] for r in rows],
        "answer_words": [len(p.split()) for p in preds],
    })


def _ragas_setup():
    from langchain_openai import ChatOpenAI
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    if not RAGAS_API_KEY:
        raise RuntimeError(
            "RAGAS needs a judge LLM: set RAGAS_API_KEY or OPENAI_API_KEY "
            "(or pass --skip-ragas)."
        )
    llm = LangchainLLMWrapper(ChatOpenAI(
        model=RAGAS_MODEL, base_url=RAGAS_BASE_URL, api_key=RAGAS_API_KEY, temperature=0,
    ))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=RAGAS_EMBED_MODEL))
    return llm, emb


def ragas_metrics(approach: str, rows: list[dict], llm, emb) -> pd.DataFrame:
    """
    Answer relevancy for every approach (fair cross-approach comparison).
    Faithfulness + context precision only where there are retrieved contexts.
    """
    from ragas import EvaluationDataset, evaluate as ragas_evaluate
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference
    from ragas.run_config import RunConfig

    has_ctx = approach == "rag"
    metrics = [ResponseRelevancy()]
    if has_ctx:
        metrics += [Faithfulness(), LLMContextPrecisionWithReference()]

    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response":   r["prediction"],
            "reference":  r["reference"],
            **({"retrieved_contexts": r["contexts"] or [""]} if has_ctx else {}),
        }
        for r in rows
    ])

    result = ragas_evaluate(
        dataset=dataset, metrics=metrics, llm=llm, embeddings=emb,
        run_config=RunConfig(max_workers=4, timeout=180, max_retries=6),
        raise_exceptions=False,          # one bad judge call → NaN, not a crashed run
        show_progress=True,
    )
    df = result.to_pandas().rename(columns={
        "answer_relevancy":                     "ragas_answer_relevancy",
        "faithfulness":                         "ragas_faithfulness",
        "llm_context_precision_with_reference": "ragas_context_precision",
    })
    keep = [c for c in df.columns if c.startswith("ragas_")]
    df   = df[keep]
    df.insert(0, "id", [r["id"] for r in rows])
    return df


def summarise(df: pd.DataFrame) -> dict:
    out = {"n": int(len(df))}
    for col in ["rouge_l", "bert_f1"]:
        lo, hi = bootstrap_ci(df[col])
        out[col] = round(float(df[col].mean()), 4)
        out[f"{col}_ci95"] = [round(lo, 4), round(hi, 4)]
    out["avg_latency_s"] = round(float(df["latency_s"].mean()), 2)
    out["p50_latency_s"] = round(float(df["latency_s"].median()), 2)
    out["p95_latency_s"] = round(float(df["latency_s"].quantile(0.95)), 2)
    out["avg_answer_words"] = round(float(df["answer_words"].mean()), 1)
    for col in [c for c in df.columns if c.startswith("ragas_")]:
        vals = df[col].dropna()
        out[col] = round(float(vals.mean()), 4) if len(vals) else None
        out[f"{col}_scored"] = int(len(vals))   # how many judge calls succeeded
    return out


def score(questions: list[dict], skip_ragas: bool):
    ids = {q["id"] for q in questions}
    llm = emb = None
    if not skip_ragas:
        llm, emb = _ragas_setup()

    per_sample, summary = [], {}
    for approach in APPROACHES:
        rows = [r for i, r in sorted(load_preds(approach).items()) if i in ids]
        if not rows:
            print(f"  {approach}: no predictions — skipped.")
            continue
        print(f"\nScoring {approach} ({len(rows)} answers) …")
        df = reference_metrics(rows)
        if not skip_ragas:
            df = df.merge(ragas_metrics(approach, rows, llm, emb), on="id", how="left")
        df.insert(0, "approach", approach)
        per_sample.append(df)
        summary[approach] = summarise(df)

    if not summary:
        raise SystemExit("Nothing to score — run without --score-only first.")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    pd.concat(per_sample).to_csv(os.path.join(OUTPUTS_DIR, "per_sample_scores.csv"), index=False)

    flat = pd.DataFrame(summary).T
    flat = flat[[c for c in flat.columns if not c.endswith("_ci95")]]
    flat.index.name = "approach"
    flat.to_csv(RESULTS_PATH)

    meta = {
        "n_questions": len(questions),
        "seed": EVAL_SEED,
        "decoding": "greedy, max_new_tokens=256",
        "ragas_judge": None if skip_ragas else RAGAS_MODEL,
        "ragas_embeddings": None if skip_ragas else RAGAS_EMBED_MODEL,
        "kb_leakage_filtered": True,
    }
    with open(RESULTS_PATH.replace(".csv", ".json"), "w") as f:
        json.dump({"meta": meta, "comparison": summary}, f, indent=2)

    print("\n" + "=" * 60 + "\n  FINAL COMPARISON\n" + "=" * 60)
    print(flat.to_string())
    print(f"\n✓ Results → {RESULTS_PATH} (+ .json, per_sample_scores.csv)")
    print("  Next: python plot_results.py")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=EVAL_SAMPLES, help="questions per approach")
    ap.add_argument("--approaches", nargs="+", default=APPROACHES, choices=APPROACHES)
    ap.add_argument("--score-only", action="store_true", help="skip generation, rescore saved predictions")
    ap.add_argument("--skip-ragas", action="store_true", help="no judge LLM available")
    args = ap.parse_args()

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    questions = pick_questions(args.n, EVAL_SEED)

    if not args.score_only:
        for approach in args.approaches:
            print(f"\n{'=' * 50}\n  GENERATE: {approach.upper()}\n{'=' * 50}")
            generate(approach, questions)

    score(questions, skip_ragas=args.skip_ragas)


if __name__ == "__main__":
    main()
