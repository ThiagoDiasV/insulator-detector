"""Consolidates the metrics of all trained models into a single scoreboard (runs/REPORT.md).

Combines the supervised route (classifiers) and the unsupervised one (anomaly) with the
metrics that matter for "confidence": recall per defect, AP/PR-AUC and recall@precision,
and AUROC for anomaly.

    poetry run python -m src.report
"""
from __future__ import annotations

import glob
import json
import os

from src.common.config import RUNS_DIR


def load_classifiers() -> list[dict]:
    rows = []
    for p in sorted(glob.glob(str(RUNS_DIR / "classifier" / "*" / "metrics.json"))):
        m = json.load(open(p))
        ops = m.get("defect_operating_points", {})
        defects = []
        for c, d in m["per_class"].items():
            if c == "good":
                continue
            o = ops.get(c, {})
            defects.append({
                "defect": c,
                "recall": round(d["recall"], 3),
                "precision": round(d["precision"], 3),
                "ap": round(d["ap"], 3) if d["ap"] is not None else None,
                "recall_at_p90": round(o.get("recall_at_precision_0.9", 0.0), 3),
            })
        rows.append({
            "component": m["component"],
            "model": m["model"],
            "macro_f1": round(m["best_macro_f1"], 3),
            "split_mode": m.get("split_mode"),
            "val": m["split"]["val"],
            "defects": defects,
        })
    return rows


def load_anomaly() -> list[dict]:
    rows = []
    for p in sorted(glob.glob(str(RUNS_DIR / "anomaly" / "*" / "metrics.json"))):
        if os.path.basename(os.path.dirname(p)).startswith("_"):
            continue  # ignore _smoke
        m = json.load(open(p))
        met = m.get("metrics", {})
        rows.append({
            "component": m["component"],
            "model": m["model"],
            "defects": m.get("abnormal_dirs"),
            "image_auroc": round(met.get("image_AUROC", 0.0), 3),
            "image_f1": round(met.get("image_F1Score", 0.0), 3),
        })
    return rows


def render_md(clf: list[dict], ano: list[dict]) -> str:
    out = ["# Model scoreboard — defect detection in insulator strings\n"]

    out.append("## Supervised route (classifiers)\n")
    out.append("| Component | Defect | macroF1 | Recall | Precision | AP | Recall@P≥0.9 |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    for r in clf:
        for d in r["defects"]:
            out.append(f"| {r['component']} | {d['defect']} | {r['macro_f1']} | "
                       f"{d['recall']} | {d['precision']} | {d['ap']} | {d['recall_at_p90']} |")
    out.append("")

    out.append("## Unsupervised route (anomaly)\n")
    if ano:
        out.append("| Component | Algorithm | Defect(s) | AUROC | F1 |")
        out.append("|---|---|---|---:|---:|")
        for r in ano:
            defs = ", ".join(d.split("/")[-1] for d in (r["defects"] or []))
            out.append(f"| {r['component']} | {r['model']} | {defs} | {r['image_auroc']} | {r['image_f1']} |")
    else:
        out.append("_(no anomaly model trained yet)_")
    out.append("")

    out.append("## Confidence notes")
    out.append("- Metrics on a **per-frame anti-leakage split** (no frame crosses train/val).")
    out.append("- Bar = **defect recall** and **recall@precision≥0.9**, not accuracy.")
    out.append("- Image-level AUROC (no pixel mask in the dataset).")
    return "\n".join(out)


def main() -> None:
    clf, ano = load_classifiers(), load_anomaly()
    md = render_md(clf, ano)
    out_path = RUNS_DIR / "REPORT.md"
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
