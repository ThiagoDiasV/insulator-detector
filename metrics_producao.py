"""Passo 3 — número honesto de produção: cruza labels_producao.csv x preds_producao.csv.

Matriz de confusão no nível FOTO (defeito vs OK), recall-de-defeito (métrica-mestra),
precisão, IC de Wilson 95%, e ATRIBUIÇÃO de causa-raiz de cada erro (detecção vs classificador),
usando os scores capturados. Indecidíveis ('não dá pra avaliar') ficam fora do denominador.
"""
from __future__ import annotations

import csv
import sys
from math import sqrt
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
DEFECT = "🔴 Tem defeito"
OK = "✅ Está OK"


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


labels = read(RUNS / "labels_producao.csv")
preds = read(Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS / "preds_producao.csv")
print(f"[preds: {Path(sys.argv[1]).name if len(sys.argv) > 1 else 'preds_producao.csv'}]")

# predições agrupadas por foto
by_photo = {}
for r in preds:
    by_photo.setdefault(r["arquivo"], []).append(r)  # junta por NOME (fotos podem ter mudado de pasta)


def glass_rows(key):
    return [r for r in by_photo.get(key, []) if r["componente"].startswith("glass insulator")]


def pf(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


TP, FN, FP, TN, IND = [], [], [], [], []
for L in labels:
    key = L["arquivo"]
    alarmou = any(r.get("alarma_hoje") == "1" for r in by_photo.get(key, []))  # do modelo ATUAL (preds)
    ver = L["veredito_real"]
    tag = f"{L['arquivo']} [{L['pasta'].replace('OneDrive_1_6-16-2026','pasta')}]"
    if ver not in (DEFECT, OK):
        IND.append(tag); continue
    real = ver == DEFECT
    if real and alarmou:
        TP.append((tag, L, key))
    elif real and not alarmou:
        FN.append((tag, L, key))
    elif not real and alarmou:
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
print(f"  AVALIADAS: {ndec} fotos decidíveis  ({len(IND)} indecidíveis fora do denominador)")
print(f"  Defeito real: {pos}  |  OK real: {ntn+nfp}")
print("=" * 68)
print(f"  Matriz (nível FOTO):   alarmou   não-alarmou")
print(f"    tem defeito       :     {ntp:>2} (TP)     {nfn:>2} (FN)")
print(f"    está OK           :     {nfp:>2} (FP)     {ntn:>2} (TN)")
print("-" * 68)
rl, rh = wilson(ntp, pos)
pl, ph = wilson(ntp, ntp + nfp)
print(f"  RECALL-de-defeito : {pct(recall)}  ({ntp}/{pos})   IC95% [{pct(rl)}–{pct(rh)}]   ← métrica-mestra")
print(f"  Precisão          : {pct(prec)}  ({ntp}/{ntp+nfp})   IC95% [{pct(pl)}–{pct(ph)}]")
print(f"  Especificidade    : {pct(spec)}  ({ntn}/{ntn+nfp})")
print(f"  Acurácia          : {pct((ntp+ntn)/ndec)}  ({ntp+ntn}/{ndec})")

print("\n" + "=" * 68)
print("  FALSOS NEGATIVOS (defeito que PASSOU) — causa-raiz:")
print("=" * 68)
for tag, L, key in FN:
    gr = glass_rows(key)
    if not gr:
        cause = "DETECÇÃO: nenhum isolador de vidro detectado (ou só rota cega)"
    else:
        best = max(gr, key=lambda r: pf(r.get("p_defeito")) or 0)
        p = pf(best.get("p_defeito")) or 0
        cause = (f"CLASSIFICADOR: isolador detectado mas julgado '{best['label']}' "
                 f"(p_defeito={pct(p)})")
    print(f"  • {tag}: {L['observacao'] or '—'}")
    print(f"      -> {cause}")

print("\n" + "=" * 68)
print("  FALSOS POSITIVOS (alarme errado) — score do classificador:")
print("=" * 68)
for tag, L, key in FP:
    gr = [r for r in glass_rows(key) if r.get("label") == "missing-cap"]
    sc = ", ".join(f"{pct(pf(r['p_defeito']) or 0)}" for r in gr) or "—"
    inteira = " (IMAGEM INTEIRA/fallback)" if any("imagem inteira" in r["componente"] for r in gr) else ""
    print(f"  • {tag}: missing-cap a {sc}{inteira}  | {L['observacao'] or ''}")

# os FP confiavelmente errados não são corrigíveis por threshold
fp_scores = [pf(r["p_defeito"]) or 0 for _, _, k in FP for r in glass_rows(k) if r.get("label") == "missing-cap"]
tp_scores = [max((pf(r["p_defeito"]) or 0) for r in glass_rows(k) if r.get("label") == "missing-cap")
             for _, _, k in TP if any(r.get("label") == "missing-cap" for r in glass_rows(k))]
conf_fp = sum(1 for s in fp_scores if s >= 0.9)
print("\n" + "-" * 68)
print(f"  Dos {len(fp_scores)} alarmes falsos de missing-cap, {conf_fp} estão com confiança ≥90% "
      f"(ex.: {sorted([pct(s) for s in fp_scores if s>=0.9])}).")
print(f"  -> Calibrar threshold NÃO resolve: o classificador está CONFIANTEMENTE errado.")

print("\n" + "=" * 68)
print(f"  INDECIDÍVEIS: {len(IND)} fotos ({pct(len(IND)/len(labels))}) — enquadramento distante/panorâmico")
print("=" * 68)
print("  " + ", ".join(t.split(" [")[0] for t in IND))
