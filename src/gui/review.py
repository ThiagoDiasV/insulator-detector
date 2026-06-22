"""Aba 'Revisão' — o engenheiro confirma a verdade nas fotos reais (por torre, em lotes).

Persistência À PROVA DE PERDA: cada foto é gravada DIRETO no disco (lê o CSV, atualiza UMA
linha, regrava). Nada depende de "estado de sessão" — deslogar/fechar/cair a luz NÃO perde
o trabalho, e nunca sobrescreve o que já foi salvo. Grava em runs/labels_producao.csv.

Sem dependência de torch/gradio no import — recebe o módulo `gr` pronto via build_review_tab.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PREDS = RUNS / "preds_producao.csv"
ANNOT = RUNS / "medicao_producao"
LABELS = RUNS / "labels_producao.csv"

VEREDITOS = ["🔴 Tem defeito", "✅ Está OK", "❓ Não dá pra avaliar"]
DEFEITOS = ["disco faltando", "ferrugem", "ninho de pássaro", "outro"]
LBL_COLS = ["arquivo", "pasta", "modelo_alarmou", "veredito_real", "defeitos", "observacao"]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:  # -sig: tolera o BOM dos CSVs gravados com utf-8-sig
        return list(csv.DictReader(f))


def load_photos() -> list[dict]:
    """Reconstrói as fotos na ordem do CSV (a imagem anotada vem da coluna 'anotada')."""
    order, groups = [], {}
    for r in _read_csv(PREDS):
        key = (r["pasta"], r["arquivo"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    photos = []
    for idx, (pasta, arquivo) in enumerate(order, 1):
        if pasta == "Real Data":   # raiz = fotos antigas já rotuladas -> fora da revisão das torres
            continue
        rs = groups[(pasta, arquivo)]
        anot = rs[0].get("anotada", "")  # nome da imagem anotada, gravado no CSV (robusto a fotos sem detecção)
        annotated = ANNOT / (anot or f"{idx:02d}_{Path(arquivo).stem}.jpg")
        photos.append({
            "arquivo": arquivo, "pasta": pasta,
            "annotated": str(annotated) if annotated.exists() else None,
            "alarmou": any(r.get("alarma_hoje") == "1" for r in rs),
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
    alarmed = [r for r in rs if r.get("alarma_hoje") == "1"]
    if alarmed:
        det = "; ".join(f"{r['componente']}: {r['label']} ({_pf(r.get('p_defeito')) or 0:.0%})" for r in alarmed)
        lines.append(f"**Modelo: 🔴 ALARMOU** — {det}")
    else:
        lines.append(f"**Modelo: ✅ sem alarme** ({len(rs)} componente(s))")
    duv = [f"{r['componente']} ({_pf(r['p_defeito']):.0%})" for r in rs
           if r.get("alarma_hoje") != "1" and (_pf(r.get("p_defeito")) or 0) >= 0.30]
    if duv:
        lines.append(f"🟡 _em dúvida (quase defeito — olhe com atenção): {', '.join(duv)}_")
    ano = [r for r in rs if r.get("rota") == "anomaly"]
    if ano:
        lines.append(f"⚪ _{len(ano)} componente(s) na rota de anomalia (hoje sem alarme)_")
    return "  \n".join(lines)


def load_labels() -> dict:
    return {(r["pasta"], r["arquivo"]): r for r in _read_csv(LABELS)}


def _write_labels(labels: dict) -> None:
    tmp = LABELS.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LBL_COLS)
        w.writeheader()
        w.writerows(labels.values())
    tmp.replace(LABELS)  # troca atômica (não corrompe o arquivo se cair no meio)


def save_label(pasta, arquivo, alarmou, veredito, defeitos, obs) -> None:
    """Lê o disco, atualiza UMA foto e regrava — nunca sobrescreve com estado de sessão velho."""
    labels = load_labels()
    labels[(pasta, arquivo)] = {
        "arquivo": arquivo, "pasta": pasta, "modelo_alarmou": "1" if alarmou else "0",
        "veredito_real": veredito or "", "defeitos": ", ".join(defeitos or []),
        "observacao": (obs or "").replace("\n", " ").strip(),
    }
    _write_labels(labels)


def _tower_key(t: str):
    m = re.match(r"[Tt](\d+)$", t)
    return (0, int(m.group(1))) if m else (1, t)


def build_review_tab(gr) -> None:
    photos = load_photos()
    if not photos:
        gr.Markdown("⚠️ Não achei `runs/preds_producao.csv`. Rode a medição primeiro "
                    "(`measure_real.py`) para gerar as predições e as fotos anotadas.")
        return
    if not LABELS.exists():
        _write_labels({})
    towers = sorted({p["pasta"] for p in photos}, key=_tower_key)
    TODAS = "— todas as torres —"
    ntot = len(photos)

    def subset(tower):
        return [p for p in photos if tower == TODAS or p["pasta"] == tower]

    def first_unreviewed(sub, labels):
        for j, p in enumerate(sub):
            if not labels.get((p["pasta"], p["arquivo"]), {}).get("veredito_real"):
                return j
        return max(0, len(sub) - 1)

    def render(tower, i):
        sub = subset(tower)
        labels = load_labels()                       # SEMPRE do disco -> contagem real, à prova de logoff
        if not sub:
            return 0, None, "_Sem fotos nesta torre._", "", None, [], ""
        i = max(0, min(len(sub) - 1, int(i)))
        p = sub[i]
        saved = labels.get((p["pasta"], p["arquivo"]), {})
        ver = saved.get("veredito_real") or None
        defs = [d for d in DEFEITOS if d in (saved.get("defeitos") or "")]
        ob = saved.get("observacao") or ""
        tphotos = [q for q in photos if q["pasta"] == p["pasta"]]   # a torre REAL da foto atual
        done_tower = sum(1 for q in tphotos if labels.get((q["pasta"], q["arquivo"]), {}).get("veredito_real"))
        done_all = sum(1 for v in labels.values() if v.get("veredito_real"))
        pos = tphotos.index(p) + 1
        prog = (f"**Torre {p['pasta']}** · `{p['arquivo']}` (foto {pos} de {len(tphotos)} desta torre)  \n"
                f"Torre {p['pasta']}: **{done_tower}/{len(tphotos)}**" + ("  ✅" if done_tower >= len(tphotos) else "")
                + f"  ·  Total geral: **{done_all}/{ntot}**")
        return i, p["annotated"], prog, model_summary(p), ver, defs, ob

    init = render(TODAS, first_unreviewed(subset(TODAS), load_labels()))

    gr.Markdown("### 📋 Revisão por torre (em lotes)\n"
                "Escolha uma **torre**, marque o **veredito REAL** e clique em salvar. "
                "💾 **Cada foto vai pro disco na hora** — pode deslogar, fechar ou cair a luz que "
                "**não perde** nada, e retoma de onde parou.")
    tower_dd = gr.Dropdown([TODAS] + towers, value=TODAS, label="🗼 Torre (lote a revisar)")
    idx_st = gr.State(init[0])
    with gr.Row():
        with gr.Column(scale=6):
            img = gr.Image(value=init[1], label="Foto anotada", height=560, type="filepath")
        with gr.Column(scale=4):
            prog = gr.Markdown(init[2])
            info = gr.Markdown(init[3])
            veredito = gr.Radio(VEREDITOS, value=init[4], label="✏️ Veredito REAL (o que você vê)")
            defeitos = gr.CheckboxGroup(DEFEITOS, value=init[5], label="Qual defeito? (se houver)")
            obs = gr.Textbox(value=init[6], label="Observação (opcional)",
                             placeholder="ex.: faltou o disco do meio; alarme no lugar errado")
            with gr.Row():
                prev = gr.Button("⬅ Anterior")
                nxt = gr.Button("💾 Salvar e próxima ➡", variant="primary")
            with gr.Row():
                refresh = gr.Button("🔄 Atualizar progresso")
                dl = gr.DownloadButton("📥 Baixar planilha", value=str(LABELS))

    outs = [idx_st, img, prog, info, veredito, defeitos, obs]

    def navigate(tower, i, delta, ver, defs, ob):
        sub = subset(tower)
        if sub and ver:                       # grava no disco só se marcou um veredito
            p = sub[max(0, min(len(sub) - 1, int(i)))]
            save_label(p["pasta"], p["arquivo"], p["alarmou"], ver, defs, ob)
        ni = (max(0, min(len(sub) - 1, int(i) + delta)) if sub else 0)
        return render(tower, ni)

    def on_tower(tower):
        return render(tower, first_unreviewed(subset(tower), load_labels()))

    nxt.click(lambda t, i, v, d, o: navigate(t, i, 1, v, d, o),
              [tower_dd, idx_st, veredito, defeitos, obs], outs)
    prev.click(lambda t, i, v, d, o: navigate(t, i, -1, v, d, o),
               [tower_dd, idx_st, veredito, defeitos, obs], outs)
    refresh.click(render, [tower_dd, idx_st], outs)
    tower_dd.change(on_tower, [tower_dd], outs)
