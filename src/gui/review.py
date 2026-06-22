"""'Review' tab — the engineer confirms ground truth on the real photos (per tower, in batches).

LOSS-PROOF persistence: each photo is written STRAIGHT to disk (read the CSV, update ONE
row, rewrite). Nothing relies on "session state" — logging off/closing/losing power does NOT lose
the work, and it never overwrites what was already saved. Writes to runs/labels.csv.

No torch/gradio dependency at import — receives the ready `gr` module via build_review_tab.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PREDS = RUNS / "predictions.csv"
ANNOT = RUNS / "annotated"
LABELS = RUNS / "labels.csv"

# Verdict / defect options. These exact strings are written to labels.csv and matched by the
# analysis scripts (metrics_production, analyze_towers, ...) — keep them in sync if you edit them.
VERDICTS = ["🔴 Has defect", "✅ OK", "❓ Cannot assess"]
DEFECTS = ["missing cap", "rust", "bird nest", "other"]
LBL_COLS = ["file", "folder", "model_alarmed", "verdict", "defects", "note"]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:  # -sig: tolerates the BOM of CSVs written with utf-8-sig
        return list(csv.DictReader(f))


def load_photos() -> list[dict]:
    """Rebuilds the photos in CSV order (the annotated image comes from the 'annotated' column)."""
    order, groups = [], {}
    for r in _read_csv(PREDS):
        key = (r["folder"], r["file"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    photos = []
    for idx, (folder, file) in enumerate(order, 1):
        if folder == "Real Data":   # root = old already-labeled photos -> out of the tower review
            continue
        rs = groups[(folder, file)]
        anot = rs[0].get("annotated", "")  # name of the annotated image, written to the CSV (robust to photos with no detection)
        annotated = ANNOT / (anot or f"{idx:02d}_{Path(file).stem}.jpg")
        photos.append({
            "file": file, "folder": folder,
            "annotated": str(annotated) if annotated.exists() else None,
            "alarmed": any(r.get("alarm_today") == "1" for r in rs),
            "rows": rs,
        })
    return photos


def _pf(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def model_summary(photo: dict) -> str:
    rs = photo["rows"]
    lines = []
    alarmed = [r for r in rs if r.get("alarm_today") == "1"]
    if alarmed:
        det = "; ".join(f"{r['component']}: {r['label']} ({_pf(r.get('p_defect')) or 0:.0%})" for r in alarmed)
        lines.append(f"**Model: 🔴 ALARMED** — {det}")
    else:
        lines.append(f"**Model: ✅ no alarm** ({len(rs)} component(s))")
    borderline = [f"{r['component']} ({_pf(r['p_defect']):.0%})" for r in rs
                  if r.get("alarm_today") != "1" and (_pf(r.get("p_defect")) or 0) >= 0.30]
    if borderline:
        lines.append(f"🟡 _borderline (almost defect — look closely): {', '.join(borderline)}_")
    anom = [r for r in rs if r.get("route") == "anomaly"]
    if anom:
        lines.append(f"⚪ _{len(anom)} component(s) on the anomaly route (no alarm today)_")
    return "  \n".join(lines)


def load_labels() -> dict:
    return {(r["folder"], r["file"]): r for r in _read_csv(LABELS)}


def _write_labels(labels: dict) -> None:
    tmp = LABELS.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LBL_COLS)
        w.writeheader()
        w.writerows(labels.values())
    tmp.replace(LABELS)  # atomic swap (doesn't corrupt the file if it crashes mid-write)


def save_label(folder, file, alarmed, verdict, defects, obs) -> None:
    """Reads the disk, updates ONE photo and rewrites — never overwrites with stale session state."""
    labels = load_labels()
    labels[(folder, file)] = {
        "file": file, "folder": folder, "model_alarmed": "1" if alarmed else "0",
        "verdict": verdict or "", "defects": ", ".join(defects or []),
        "note": (obs or "").replace("\n", " ").strip(),
    }
    _write_labels(labels)


def _tower_key(t: str):
    m = re.match(r"[Tt](\d+)$", t)
    return (0, int(m.group(1))) if m else (1, t)


def build_review_tab(gr) -> None:
    photos = load_photos()
    if not photos:
        gr.Markdown("⚠️ Couldn't find `runs/predictions.csv`. Run the measurement first "
                    "(`measure_real.py`) to generate the predictions and annotated photos.")
        return
    if not LABELS.exists():
        _write_labels({})
    towers = sorted({p["folder"] for p in photos}, key=_tower_key)
    ALL_TOWERS = "— all towers —"
    ntot = len(photos)

    def subset(tower):
        return [p for p in photos if tower == ALL_TOWERS or p["folder"] == tower]

    def first_unreviewed(sub, labels):
        for j, p in enumerate(sub):
            if not labels.get((p["folder"], p["file"]), {}).get("verdict"):
                return j
        return max(0, len(sub) - 1)

    def render(tower, i):
        sub = subset(tower)
        labels = load_labels()                       # ALWAYS from disk -> real count, logoff-proof
        if not sub:
            return 0, None, "_No photos in this tower._", "", None, [], ""
        i = max(0, min(len(sub) - 1, int(i)))
        p = sub[i]
        saved = labels.get((p["folder"], p["file"]), {})
        ver = saved.get("verdict") or None
        defs = [d for d in DEFECTS if d in (saved.get("defects") or "")]
        ob = saved.get("note") or ""
        tphotos = [q for q in photos if q["folder"] == p["folder"]]   # the REAL tower of the current photo
        done_tower = sum(1 for q in tphotos if labels.get((q["folder"], q["file"]), {}).get("verdict"))
        done_all = sum(1 for v in labels.values() if v.get("verdict"))
        pos = tphotos.index(p) + 1
        prog = (f"**Tower {p['folder']}** · `{p['file']}` (photo {pos} of {len(tphotos)} in this tower)  \n"
                f"Tower {p['folder']}: **{done_tower}/{len(tphotos)}**" + ("  ✅" if done_tower >= len(tphotos) else "")
                + f"  ·  Overall total: **{done_all}/{ntot}**")
        return i, p["annotated"], prog, model_summary(p), ver, defs, ob

    init = render(ALL_TOWERS, first_unreviewed(subset(ALL_TOWERS), load_labels()))

    gr.Markdown("### 📋 Review by tower (in batches)\n"
                "Pick a **tower**, mark the **REAL verdict** and click save. "
                "💾 **Each photo is saved to disk immediately** — you can log off, close, or lose power and "
                "**nothing is lost**; it resumes where you left off.")
    tower_dd = gr.Dropdown([ALL_TOWERS] + towers, value=ALL_TOWERS, label="🗼 Tower (batch to review)")
    idx_st = gr.State(init[0])
    with gr.Row():
        with gr.Column(scale=6):
            img = gr.Image(value=init[1], label="Annotated photo", height=560, type="filepath")
        with gr.Column(scale=4):
            prog = gr.Markdown(init[2])
            info = gr.Markdown(init[3])
            verdict = gr.Radio(VERDICTS, value=init[4], label="✏️ REAL verdict (what you see)")
            defects = gr.CheckboxGroup(DEFECTS, value=init[5], label="Which defect? (if any)")
            obs = gr.Textbox(value=init[6], label="Note (optional)",
                             placeholder="e.g.: middle cap missing; alarm in the wrong place")
            with gr.Row():
                prev = gr.Button("⬅ Previous")
                nxt = gr.Button("💾 Save and next ➡", variant="primary")
            with gr.Row():
                refresh = gr.Button("🔄 Refresh progress")
                dl = gr.DownloadButton("📥 Download spreadsheet", value=str(LABELS))

    outs = [idx_st, img, prog, info, verdict, defects, obs]

    def navigate(tower, i, delta, ver, defs, ob):
        sub = subset(tower)
        if sub and ver:                       # writes to disk only if a verdict was marked
            p = sub[max(0, min(len(sub) - 1, int(i)))]
            save_label(p["folder"], p["file"], p["alarmed"], ver, defs, ob)
        ni = (max(0, min(len(sub) - 1, int(i) + delta)) if sub else 0)
        return render(tower, ni)

    def on_tower(tower):
        return render(tower, first_unreviewed(subset(tower), load_labels()))

    nxt.click(lambda t, i, v, d, o: navigate(t, i, 1, v, d, o),
              [tower_dd, idx_st, verdict, defects, obs], outs)
    prev.click(lambda t, i, v, d, o: navigate(t, i, -1, v, d, o),
               [tower_dd, idx_st, verdict, defects, obs], outs)
    refresh.click(render, [tower_dd, idx_st], outs)
    tower_dd.change(on_tower, [tower_dd], outs)
