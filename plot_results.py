"""
plot_results.py — README charts from saved results (CPU, no models needed).

  assets/results_chart.png   ROUGE-L / BERTScore (with 95% CIs when available) / latency
  assets/ragas_chart.png     RAGAS scores, if the eval produced them
  assets/training_loss.png   training loss curve from assets/training_loss.csv

Run:
    python plot_results.py                       # uses outputs/comparison_results.json
    python plot_results.py --results assets/comparison_results.json
"""

import os
import json
import shutil
import argparse

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE   = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

ORDER  = ["base", "finetuned", "rag"]
LABELS = {"base": "Base", "finetuned": "Fine-tuned", "rag": "Fine-tuned\n+ RAG"}
COLORS = {"base": "#73726c", "finetuned": "#2a78d6", "rag": "#1baf7a"}

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})


def _bar(ax, comp, metric, title, fmt="{:.4f}", from_zero=False):
    names = [a for a in ORDER if a in comp]
    vals  = [comp[a][metric] for a in names]
    err   = None
    if all(f"{metric}_ci95" in comp[a] for a in names):
        lo = [v - comp[a][f"{metric}_ci95"][0] for a, v in zip(names, vals)]
        hi = [comp[a][f"{metric}_ci95"][1] - v for a, v in zip(names, vals)]
        err = [lo, hi]
    bars = ax.bar([LABELS[a] for a in names], vals, yerr=err, capsize=5, width=0.55,
                  color=[COLORS[a] for a in names], error_kw={"elinewidth": 1.2})
    top = max(vals if err is None else [v + h for v, h in zip(vals, err[1])])
    bot = min(vals if err is None else [v - l for v, l in zip(vals, err[0])])
    pad = (top - bot) * 0.35 or top * 0.1
    ax.set_ylim(0 if from_zero else max(0, bot - pad), top + pad)
    for b, v in zip(bars, vals):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    xytext=(10 if err else 0, 4), textcoords="offset points",
                    ha="left" if err else "center", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", visible=False)


def results_chart(comp, n):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    _bar(axes[0], comp, "rouge_l", "ROUGE-L  (higher is better)")
    _bar(axes[1], comp, "bert_f1", "BERTScore F1  (higher is better)")
    _bar(axes[2], comp, "avg_latency_s", "Avg latency, seconds  (lower is better)", "{:.1f}s",
         from_zero=True)
    sub = f"n = {n} held-out questions" + (" · error bars = 95% bootstrap CI"
                                           if "rouge_l_ci95" in next(iter(comp.values())) else "")
    fig.suptitle(f"Mistral-7B on ChatDoctor — Base vs QLoRA vs QLoRA + RAG\n{sub}",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    out = os.path.join(ASSETS, "results_chart.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"✓ {out}")


def ragas_chart(comp):
    metrics = [("ragas_answer_relevancy", "Answer relevancy"),
               ("ragas_faithfulness", "Faithfulness"),
               ("ragas_context_precision", "Context precision")]
    rows = [(a, m, lbl, comp[a].get(m)) for m, lbl in metrics for a in ORDER
            if a in comp and comp[a].get(m) is not None]
    if not rows:
        print("· no RAGAS scores in results — skipped ragas_chart.png")
        return
    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels, x = [], 0
    for m, lbl in metrics:
        group = [r for r in rows if r[1] == m]
        if not group:
            continue
        for a, _, _, v in group:
            ax.bar(x, v, color=COLORS[a], width=0.8, label=LABELS[a].replace("\n", " "))
            ax.annotate(f"{v:.3f}", (x, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontweight="bold")
            x += 1
        labels.append((x - len(group) / 2 - 0.5, lbl))
        x += 0.8
    ax.set_xticks([p for p, _ in labels], [l for _, l in labels])
    ax.set_ylim(0, 1.1)
    handles, names = ax.get_legend_handles_labels()
    uniq = dict(zip(names, handles))
    ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="upper right")
    ax.set_title("RAGAS (LLM-judged, 0–1)", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out = os.path.join(ASSETS, "ragas_chart.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"✓ {out}")


def loss_chart():
    path = os.path.join(ASSETS, "training_loss.csv")
    if not os.path.exists(path):
        print("· no assets/training_loss.csv — skipped training_loss.png")
        return
    df = pd.read_csv(path)
    smooth = df["training_loss"].rolling(5, min_periods=1, center=True).mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(df["step"], df["training_loss"], color=COLORS["finetuned"], alpha=0.35, lw=1.2,
            label="loss (logged every 50 steps)")
    ax.plot(df["step"], smooth, color=COLORS["finetuned"], lw=2.4, label="5-point moving average")
    first, last = df["training_loss"].iloc[0], smooth.iloc[-1]
    ax.annotate(f"{first:.2f}", (df["step"].iloc[0], first), xytext=(8, 0),
                textcoords="offset points", va="center", fontweight="bold")
    ax.annotate(f"{last:.2f}", (df["step"].iloc[-1], last), xytext=(8, 0),
                textcoords="offset points", va="center", fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("QLoRA training loss — 1 epoch, 2,524 steps", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(ASSETS, "training_loss.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"✓ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "outputs", "comparison_results.json"))
    args = ap.parse_args()

    os.makedirs(ASSETS, exist_ok=True)
    loss_chart()

    path = args.results if os.path.exists(args.results) else os.path.join(ASSETS, "comparison_results.json")
    with open(path) as f:
        data = json.load(f)
    comp = data["comparison"]
    n    = data.get("meta", {}).get("n_questions") or next(iter(comp.values())).get("n", 50)
    results_chart(comp, n)
    ragas_chart(comp)

    # Keep the committed copy of the numbers in sync with the charts
    for name in ("comparison_results.json", "comparison_results.csv", "per_sample_scores.csv"):
        src = os.path.join(os.path.dirname(path), name)
        dst = os.path.join(ASSETS, name)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)
            print(f"✓ copied {name} → assets/")


if __name__ == "__main__":
    main()
