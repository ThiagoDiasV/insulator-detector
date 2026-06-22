"""Step 3 — honest production number: cross-references labels.csv x predictions.csv.

Confusion matrix at the PHOTO level (defect vs OK), defect-recall (master metric),
precision, 95% Wilson CI, and root-cause ATTRIBUTION of each error (detection vs classifier),
using the captured scores. Undecidable ones ('cannot be evaluated') are excluded from the denominator.
"""
from __future__ import annotations

import csv
import sys
from math import sqrt
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
DEFECT = "🔴 Has defect"
OK = "✅ OK"


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(x):
    return f"{x*100:.0f}%"


labels = read(RUNS / "labels.csv")
preds = read(Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS / "predictions.csv")
print(f"[preds: {Path(sys.argv[1]).name if len(sys.argv) > 1 else 'predictions.csv'}]")

# predictions grouped by photo
by_photo = {}
for r in preds:
    by_photo.setdefault(r["file"], []).append(r)  # group by NAME (photos may have changed folders)


def glass_rows(key):
    return [r for r in by_photo.get(key, []) if r["component"].startswith("glass insulator")]


def pf(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


TP, FN, FP, TN, IND = [], [], [], [], []
for L in labels:
    key = L["file"]
    alarmed = any(r.get("alarm_today") == "1" for r in by_photo.get(key, []))  # from CURRENT model (preds)
    ver = L["verdict"]
    tag = f"{L['file']} [{L['folder'].replace('OneDrive_1_6-16-2026','folder')}]"
    if ver not in (DEFECT, OK):
        IND.append(tag); continue
    real = ver == DEFECT
    if real and alarmed:
        TP.append((tag, L, key))
    elif real and not alarmed:
        FN.append((tag, L, key))
    elif not real and alarmed:
        FP.append((tag, L, key))
    else:
        TN.append((tag, L, key))

ntp, nfn, nfp, ntn = len(TP), len(FN), len(FP), len(TN)
ndec = ntp + nfn + nfp + ntn
pos = ntp + nfn
recall = ntp / pos if pos else 0
prec = ntp / (ntp + nfp) if (ntp + nfp) else 0
spec = ntn / (ntn + nfp) if (ntn + nfp) else 0

print("=" * 68)
print(f"  EVALUATED: {ndec} decidable photos  ({len(IND)} undecidable excluded from denominator)")
print(f"  Real defect: {pos}  |  Real OK: {ntn+nfp}")
print("=" * 68)
print(f"  Matrix (PHOTO level):   alarmed   not-alarmed")
print(f"    has defect        :     {ntp:>2} (TP)     {nfn:>2} (FN)")
print(f"    is OK             :     {nfp:>2} (FP)     {ntn:>2} (TN)")
print("-" * 68)
rl, rh = wilson(ntp, pos)
pl, ph = wilson(ntp, ntp + nfp)
print(f"  DEFECT-recall     : {pct(recall)}  ({ntp}/{pos})   CI95% [{pct(rl)}–{pct(rh)}]   ← master metric")
print(f"  Precision         : {pct(prec)}  ({ntp}/{ntp+nfp})   CI95% [{pct(pl)}–{pct(ph)}]")
print(f"  Specificity       : {pct(spec)}  ({ntn}/{ntn+nfp})")
print(f"  Accuracy          : {pct((ntp+ntn)/ndec)}  ({ntp+ntn}/{ndec})")

print("\n" + "=" * 68)
print("  FALSE NEGATIVES (defect that SLIPPED through) — root cause:")
print("=" * 68)
for tag, L, key in FN:
    gr = glass_rows(key)
    if not gr:
        cause = "DETECTION: no glass insulator detected (or only a blind route)"
    else:
        best = max(gr, key=lambda r: pf(r.get("p_defect")) or 0)
        p = pf(best.get("p_defect")) or 0
        cause = (f"CLASSIFIER: insulator detected but judged '{best['label']}' "
                 f"(p_defect={pct(p)})")
    print(f"  • {tag}: {L['note'] or '—'}")
    print(f"      -> {cause}")

print("\n" + "=" * 68)
print("  FALSE POSITIVES (wrong alarm) — classifier score:")
print("=" * 68)
for tag, L, key in FP:
    gr = [r for r in glass_rows(key) if r.get("label") == "missing-cap"]
    sc = ", ".join(f"{pct(pf(r['p_defect']) or 0)}" for r in gr) or "—"
    inteira = " (WHOLE IMAGE/fallback)" if any("whole image" in r["component"] for r in gr) else ""
    print(f"  • {tag}: missing-cap at {sc}{inteira}  | {L['note'] or ''}")

# the confidently-wrong FPs are not fixable by threshold
fp_scores = [pf(r["p_defect"]) or 0 for _, _, k in FP for r in glass_rows(k) if r.get("label") == "missing-cap"]
tp_scores = [max((pf(r["p_defect"]) or 0) for r in glass_rows(k) if r.get("label") == "missing-cap")
             for _, _, k in TP if any(r.get("label") == "missing-cap" for r in glass_rows(k))]
conf_fp = sum(1 for s in fp_scores if s >= 0.9)
print("\n" + "-" * 68)
print(f"  Of the {len(fp_scores)} false missing-cap alarms, {conf_fp} have confidence ≥90% "
      f"(e.g.: {sorted([pct(s) for s in fp_scores if s>=0.9])}).")
print(f"  -> Calibrating the threshold does NOT solve it: the classifier is CONFIDENTLY wrong.")

print("\n" + "=" * 68)
print(f"  UNDECIDABLE: {len(IND)} photos ({pct(len(IND)/len(labels))}) — distant/panoramic framing")
print("=" * 68)
print("  " + ", ".join(t.split(" [")[0] for t in IND))
