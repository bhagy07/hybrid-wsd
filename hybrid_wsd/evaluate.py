"""Evaluation: accuracy, per-sense P/R/F1, latency, robustness, weight sweep.

    python -m hybrid_wsd.evaluate                 # full run (downloads mBERT once, ~714 MB)
    python -m hybrid_wsd.evaluate --no-transformer
    python -m hybrid_wsd.evaluate --model-name google/muril-base-cased

Writes CSVs, plots and a Markdown summary to ``results/``.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .hybrid import HybridWSD, normalise
from .inventory import DATA_DIR, load_labelled

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def collect_raw(system: HybridWSD, rows: List[dict]) -> pd.DataFrame:
    """Score every row with every model once (raw scores + latency)."""
    recs = []
    for r in rows:
        rec = {"word": r["word"], "gold": r["sense"], "sentence": r["sentence"]}
        for name, model in system.models.items():
            t0 = time.perf_counter()
            rec[f"raw_{name}"] = model.score(r["sentence"], r["word"])
            rec[f"ms_{name}"] = (time.perf_counter() - t0) * 1000
        recs.append(rec)
    return pd.DataFrame(recs)


def predictions(system: HybridWSD, df: pd.DataFrame, model: str, w_stat: float = None, norm: str = None) -> List[str]:
    norm = norm or system.norm
    w_stat = system.w_stat if w_stat is None else w_stat
    out = []
    for _, r in df.iterrows():
        if model != "hybrid":
            s = r[f"raw_{model}"]
        else:
            ps = normalise(r["raw_statistical"], norm, system.temperature["statistical"])
            pt = normalise(r["raw_transformer"], norm, system.temperature["transformer"])
            s = {l: w_stat * ps[l] + (1 - w_stat) * pt[l] for l in ps}
        out.append(max(s, key=s.get))
    return out


def summarise(df: pd.DataFrame, preds: Dict[str, List[str]]) -> pd.DataFrame:
    rows = []
    for model, p in preds.items():
        ms = df[[c for c in df.columns if c.startswith("ms_")]].sum(1) if model == "hybrid" else df[f"ms_{model}"]
        rows.append({"model": model, "accuracy": accuracy_score(df.gold, p),
                     "macro_f1": f1_score(df.gold, p, average="macro", zero_division=0),
                     "latency_ms_mean": ms.mean(), "latency_ms_p50": ms.median(), "n": len(df)})
    return pd.DataFrame(rows)


def per_sense(df: pd.DataFrame, preds: Dict[str, List[str]]) -> pd.DataFrame:
    rows = []
    labels = sorted(set(zip(df.word, df.gold)))
    for model, p in preds.items():
        key_true = [f"{w}:{g}" for w, g in zip(df.word, df.gold)]
        key_pred = [f"{w}:{x}" for w, x in zip(df.word, p)]
        names = [f"{w}:{s}" for w, s in labels]
        pr, rc, f1, sup = precision_recall_fscore_support(key_true, key_pred, labels=names, zero_division=0)
        for (w, s), a, b, c, n in zip(labels, pr, rc, f1, sup):
            rows.append({"model": model, "word": w, "sense": s, "precision": a, "recall": b, "f1": c, "support": n})
    return pd.DataFrame(rows)


def run(lang="hi", use_transformer=True, model_name=None, pooling="both", out_dir=RESULTS_DIR, plots=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    system = HybridWSD.build(lang, use_transformer=use_transformer, model_name=model_name, pooling=pooling)
    print(f"Built system in {time.perf_counter() - t0:.1f}s; temperatures={system.temperature}; "
          f"LOO accuracy on inventory={system.loo_accuracy}")
    models = list(system.models) + (["hybrid"] if system.tr is not None else [])

    report = []
    summaries, sweeps = {}, []
    for split in ("test", "noisy"):
        path = DATA_DIR / lang / f"{split}.json"
        if not path.exists():
            continue
        df = collect_raw(system, load_labelled(path))
        preds = {m: predictions(system, df, m) for m in models}
        summ = summarise(df, preds)
        summ.insert(0, "split", split)
        summaries[split] = summ
        ps = per_sense(df, preds)
        ps.to_csv(out_dir / f"per_sense_{split}.csv", index=False)
        detail = df[["word", "gold", "sentence"]].copy()
        for m, p in preds.items():
            detail[f"pred_{m}"] = p
        detail.to_csv(out_dir / f"predictions_{split}.csv", index=False)
        if system.tr is not None:
            for norm in ("softmax", "minmax"):
                for w in np.round(np.linspace(0, 1, 11), 2):
                    acc = accuracy_score(df.gold, predictions(system, df, "hybrid", w_stat=w, norm=norm))
                    sweeps.append({"split": split, "norm": norm, "w_stat": w, "w_tr": round(1 - w, 2), "accuracy": acc})
        report.append(f"## {split} set (n={len(df)})\n\n{summ.drop(columns='split').round(3).to_markdown(index=False)}\n")
        f1_tbl = ps.pivot_table(index=["word", "sense"], columns="model", values="f1").round(2)
        report.append(f"### Per-sense F1 ({split})\n\n{f1_tbl.to_markdown()}\n")

    summary = pd.concat(summaries.values(), ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    if sweeps:
        sweep = pd.DataFrame(sweeps)
        sweep.to_csv(out_dir / "weight_sweep.csv", index=False)
        tbl = sweep.pivot_table(index="w_stat", columns=["split", "norm"], values="accuracy").round(3)
        report.append(f"## Hybrid weight sweep (accuracy)\n\n{tbl.to_markdown()}\n")
    header = (f"# Hybrid WSD evaluation ({lang})\n\nTransformer: `{model_name or ('bert-base-multilingual-cased' if use_transformer else 'none')}`"
              f" (pooling={pooling}); weights w_stat={system.w_stat:.2f}, w_tr={system.w_tr:.2f}; norm={system.norm}\n\n"
              f"Calibrated temperatures: {({k: round(v, 4) for k, v in system.temperature.items()})}  \n"
              f"Leave-one-out accuracy on sense inventory: {({k: round(v, 3) for k, v in system.loo_accuracy.items()})}\n")
    (out_dir / "results.md").write_text(header + "\n" + "\n".join(report), encoding="utf-8")

    if plots:
        _plots(summary, pd.DataFrame(sweeps) if sweeps else None, out_dir)
    print(f"\nWrote results to {out_dir}/")
    return system, summary


def _plots(summary: pd.DataFrame, sweep, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"statistical": "#4C78A8", "transformer": "#F58518", "hybrid": "#54A24B"}
    fig, axes = plt.subplots(1, 3 if sweep is not None else 2, figsize=(15 if sweep is not None else 10, 4))
    splits = list(summary.split.unique())
    models = list(summary.model.unique())
    x = np.arange(len(splits))
    wbar = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [summary[(summary.split == s) & (summary.model == m)].accuracy.mean() for s in splits]
        axes[0].bar(x + i * wbar, vals, wbar, label=m, color=colors.get(m))
    axes[0].set_xticks(x + wbar * (len(models) - 1) / 2, splits)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("accuracy"); axes[0].set_title("Accuracy"); axes[0].legend()
    test = summary[summary.split == splits[0]]
    axes[1].bar(test.model, test.latency_ms_mean, color=[colors.get(m) for m in test.model])
    axes[1].set_yscale("log"); axes[1].set_ylabel("ms / sentence (log)"); axes[1].set_title("Inference latency")
    if sweep is not None:
        for (split, norm), g in sweep.groupby(["split", "norm"]):
            axes[2].plot(g.w_stat, g.accuracy, marker="o", ls="-" if norm == "softmax" else "--", label=f"{split} / {norm}")
        axes[2].set_xlabel("w_stat  (w_tr = 1 - w_stat)"); axes[2].set_ylabel("accuracy")
        axes[2].set_title("Hybrid weight sweep"); axes[2].legend(fontsize=8); axes[2].set_ylim(0, 1.02)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--pooling", default="both", choices=["mean", "target", "both"])
    ap.add_argument("--out", default=str(RESULTS_DIR))
    a = ap.parse_args()
    run(a.lang, not a.no_transformer, a.model_name, a.pooling, a.out)


if __name__ == "__main__":
    main()
