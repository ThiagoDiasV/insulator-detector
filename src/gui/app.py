"""Interface gráfica (Gradio) de inspeção de cadeias de isoladores.

UX para usuário comum (engenheiro eletricista, não ML): envia a foto da cadeia e vê,
em linguagem simples, se há defeito (disco faltando, ferrugem, ninho). Os modelos rodam
"por baixo": detector localiza os componentes -> une caixas sobrepostas -> cada componente
é avaliado por um verificador de defeito. Controles técnicos ficam no painel "Avançado".

Uso:
    python -m src.gui.app                   # CPU, http://127.0.0.1:7860
    $env:DETECTOR_WEIGHTS="...best.pt"      # fixa um modelo específico do detector
    $env:GUI_DEVICE=0                        # usa a GPU
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.common.config import DET_VAL_IMAGES, RUNS_DIR
from src.pipeline.routing import ROUTING, Judge, judge_for
from src.pipeline.run import Judges

DEVICE = os.environ.get("GUI_DEVICE", "cpu")
PORT = int(os.environ.get("GUI_PORT", "7860"))
CONF_DEFAULT = 0.25  # escolha do usuário: + precisão (DJI_0317 fica OK, menos falso alarme) ao custo de recall (DJI_0577 some)
DET_IMGSZ = int(os.environ.get("DET_IMGSZ", "1280"))  # 1280 pega os defeitos com mais consistência (1536 fazia defeitos sumirem)
DET_SCALES = tuple(int(s) for s in os.environ.get("DET_SCALES", "1280,2048").split(","))  # detecção multi-escala (o mesmo isolador some em escala única)

# Modelos do classificador de disco-faltando, p/ o --model (A/B). 'atual' = o best.pt vigente.
_CLS_DIR = RUNS_DIR / "classifier"
GLASS_MODELS = {
    "atual":    _CLS_DIR / "glass-insulator_efficientnet_b0" / "best.pt",
    "FT1":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft" / "best.pt",
    "FT2":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft2" / "best.pt",
    "ft3":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft3" / "best.pt",
    "prodaug":  _CLS_DIR / "glass-insulator_efficientnet_b0_prodaug" / "best.pt",
    "baseline": _CLS_DIR / "glass-insulator_efficientnet_b0" / "best.pt.baseline",
}

# Cores (RGB)
COLOR_DEFECT = (220, 40, 40)   # vermelho: defeito
COLOR_OK = (40, 175, 75)       # verde: sem defeito
COLOR_NONE = (140, 140, 140)   # cinza: localizado / não verificado

# Tradução para o usuário (PT-BR). Ajustável conforme a terminologia da equipe.
DEFECT_PT = {"rust": "ferrugem", "missing-cap": "disco faltando", "bird-nest": "ninho de pássaro"}
COMPONENT_PT = {
    "glass insulator": "isolador de vidro",
    "polymer insulator": "isolador polimérico",
    "spacer": "espaçador",
    "stockbridge damper": "amortecedor Stockbridge",
    "spiral damper": "amortecedor espiral",
    "sphere": "esfera de sinalização",
    "tower id plate": "placa de identificação",
    "yoke": "balancim",
    "yoke suspension": "balancim de suspensão",
    "vari-grip": "emenda (vari-grip)",
    "lightning rod suspension": "suspensão do para-raios",
    "lightning rod shackle": "manilha do para-raios",
    "polymer insulator lower shackle": "manilha inferior (polimérico)",
    "polymer insulator upper shackle": "manilha superior (polimérico)",
    "polymer insulator tower shackle": "manilha da torre (polimérico)",
    "glass insulator big shackle": "manilha grande (vidro)",
    "glass insulator small shackle": "manilha pequena (vidro)",
    "glass insulator tower shackle": "manilha da torre (vidro)",
}


def comp_pt(name: str) -> str:
    return COMPONENT_PT.get(name, name)


# --------------------------------------------------------------------------- modelo
def resolve_detector_weights() -> Path | None:
    """Modelo do detector: usa DETECTOR_WEIGHTS se setado, senão o best.pt mais recente."""
    env = os.environ.get("DETECTOR_WEIGHTS")
    if env and Path(env).exists():
        return Path(env)
    cands = sorted(RUNS_DIR.glob("detector/*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


class Detector:
    def __init__(self, weights: Path, device: str):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.device = device
        self.model = YOLO(str(weights))

    def predict(self, image: Image.Image, conf: float):
        isz = DET_IMGSZ if max(image.size) > 3000 else 1280  # fotos são reduzidas a 2560 antes -> sempre 1280 (prioriza pegar o defeito)
        return self.model.predict(image, conf=conf, device=self.device, imgsz=isz, verbose=False)[0]

    def detect(self, image: Image.Image, conf: float):
        """Detecção MULTI-ESCALA -> união das caixas cruas (cls, conf, xyxy).

        O detector foi treinado em imgsz 640 com recortes fechados, então é hipersensível à
        escala em panorâmicas de drone: o MESMO isolador aparece em resoluções diferentes
        conforme o frame (ex.: DJI_0317 só em 1536/2048; DJI_0319 em 1280/2048). Rodar em
        {1280, 2048} e unir recupera detecções que uma única resolução perde; o classificador
        (robusto após o fine-tune) filtra os candidatos.
        """
        scales = DET_SCALES if max(image.size) >= 2000 else (1280,)
        raw = []
        for isz in scales:
            res = self.model.predict(image, conf=conf, device=self.device, imgsz=isz, verbose=False)[0]
            names = res.names
            raw.extend((names[int(b.cls)], float(b.conf), [float(v) for v in b.xyxy[0].tolist()])
                       for b in res.boxes)
        return raw


# Estado global (carregado uma vez)
_WEIGHTS = resolve_detector_weights()
# comandos só-informativos (--help/--list-models) não precisam do detector -> resposta rápida
_CLI_INFO = any(a in ("--list-models", "--help", "-h") for a in sys.argv)
DET: Detector | None = None if _CLI_INFO else (Detector(_WEIGHTS, DEVICE) if _WEIGHTS else None)
JUDGES = Judges(dev=DEVICE)


def judges_status() -> str:
    """Banner técnico (só no painel Avançado)."""
    have_clf, have_ano, pending = [], [], []
    for det_class, j in ROUTING.items():
        if j.kind == "classifier":
            (have_clf if j.classifier_ckpt().exists() else pending).append(det_class)
        elif j.kind == "anomaly":
            algo, run = j.best_anomaly()
            (have_ano.append(f"{det_class} [{algo}]") if run is not None else pending.append(det_class))
    parts = [f"**Detector:** `{_WEIGHTS}`" if _WEIGHTS else "⚠️ Detector ausente."]
    if have_clf:
        parts.append(f"Verificadores ativos: {', '.join(sorted(have_clf))}")
    if have_ano:
        parts.append(f"Anomalia ativa: {', '.join(sorted(have_ano))}")
    if pending:
        parts.append(f"Pendentes ({len(pending)}): {', '.join(sorted(pending)[:4])}…")
    return "  \n".join(parts)


# ------------------------------------------------------------------- situação/anotação
def user_status(det: dict) -> tuple[tuple[int, int, int], str, bool]:
    """Situação em linguagem simples -> (cor, texto, é_problema)."""
    j = det.get("judge")
    if j == "classifier":
        if det.get("status"):
            return COLOR_NONE, "não verificado", False
        if det.get("defect"):
            lab = DEFECT_PT.get(det.get("label", ""), det.get("label", ""))
            c = det.get("confidence")
            ctxt = f" ({c:.0%})" if isinstance(c, (int, float)) else ""
            return COLOR_DEFECT, f"DEFEITO: {lab}{ctxt}", True
        return COLOR_OK, "OK", False
    if j == "anomaly":
        # score de anomalia não é calibrado -> não levanta alarme para o usuário comum
        if det.get("status"):
            return COLOR_NONE, "não verificado", False
        return COLOR_OK, "OK", False
    return COLOR_NONE, "localizado", False


def _row_status(det: dict) -> str:
    _, st, problem = user_status(det)
    if problem:
        return "🔴 " + st
    if st == "OK":
        return "✅ OK"
    if st == "localizado":
        return "⬜ localizado"
    return "➖ " + st


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(image: Image.Image, dets: list[dict]) -> Image.Image:
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    thick = max(2, round(min(w, h) / 320))
    font = _font(max(14, round(min(w, h) / 42)))
    for det in dets:
        x1, y1, x2, y2 = det["bbox"]
        color, st, _ = user_status(det)
        d.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        label = f"{comp_pt(det['component'])} — {st}"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 5)
        d.rectangle([x1, ty, min(w, x1 + tw + 6), ty + th + 5], fill=color)
        d.text((x1 + 3, ty + 1), label, fill=(255, 255, 255), font=font)
    return img


# -------------------------------------------------------------------------- análise
# Regra por ESCALA (px): grande=foto aberta->zoom; pequeno+enche=treino->base; minúsculo=sem alarme falso.
_BASE_PAD = 0.2      # recorte na escala de treino -> folga maior (preserva a base ~70%)
_ZOOM_PAD = 0.05     # foto aberta -> folga pequena (não dilui o defeito)
_FRAC_TINY = 0.04    # isolador < 4% da imagem = minúsculo/distante -> avalia sem gerar falso positivo


def _pad_box(xy, W, H, m):
    x1, y1, x2, y2 = xy
    bw, bh = x2 - x1, y2 - y1
    return [max(0, x1 - m * bw), max(0, y1 - m * bh), min(W, x2 + m * bw), min(H, y2 + m * bh)]


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _merge_same_class(items):
    """Une caixas sobrepostas do MESMO componente (ex.: cadeia de isolador detectada em pedaços)."""
    from collections import defaultdict
    by = defaultdict(list)
    for cls, conf, xy in items:
        by[cls].append([conf, list(xy)])
    out = []
    for cls, lst in by.items():
        clusters = []
        for conf, xy in lst:
            for c in clusters:
                if _overlap(c[1], xy):
                    c[0] = max(c[0], conf)
                    c[1] = [min(c[1][0], xy[0]), min(c[1][1], xy[1]), max(c[1][2], xy[2]), max(c[1][3], xy[3])]
                    break
            else:
                clusters.append([conf, list(xy)])
        changed = True
        while changed:
            changed = False
            for i in range(len(clusters)):
                for k in range(i + 1, len(clusters)):
                    if _overlap(clusters[i][1], clusters[k][1]):
                        a, b = clusters[i][1], clusters[k][1]
                        clusters[i][0] = max(clusters[i][0], clusters[k][0])
                        clusters[i][1] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        clusters.pop(k); changed = True; break
                if changed: break
        out.extend((cls, c[0], c[1]) for c in clusters)
    return out


_TILE_MIN = 450  # fatia médios/grandes (acha disco faltando); minúsculos não (evita falso positivo)


def _tiles(crop, fracs=((0.5, 0.25), (0.34, 0.17))):
    """Gera segmentos sobrepostos do recorte (p/ dar resolução a cada disco)."""
    w, h = crop.size
    out = []
    for frac, sfrac in fracs:
        tw, th = max(1, int(w * frac)), max(1, int(h * frac))
        sx, sy = max(1, int(w * sfrac)), max(1, int(h * sfrac))
        y = 0
        while True:
            x = 0
            while True:
                out.append(crop.crop((x, y, min(x + tw, w), min(y + th, h))))
                if x + tw >= w:
                    break
                x += sx
            if y + th >= h:
                break
            y += sy
    return out


def _judge_component(cls, xy, img, W, H):
    """Adaptativo: recorte que ENCHE o quadro (treino) usa a base; foto ABERTA aplica zoom (fatiamento).

    Preserva o desempenho dos dados de treino como base, e só "dá zoom" quando o isolador é pequeno
    no quadro (foto de drone aberta) — onde a falha precisa ser ampliada pra aparecer.
    """
    if cls != "glass insulator":
        return JUDGES.judge(cls, img.crop(tuple(_pad_box(xy, W, H, _BASE_PAD))))
    bw, bh = xy[2] - xy[0], xy[3] - xy[1]
    if min(bw, bh) >= _TILE_MIN:
        # GRANDE em px (foto aberta de alta-res) -> ZOOM: folga pequena + fatiamento
        crop = img.crop(tuple(_pad_box(xy, W, H, _ZOOM_PAD)))
        verdicts = [JUDGES.judge(cls, t) for t in _tiles(crop)]
        verdicts.append(JUDGES.judge(cls, crop))
        defects = [v for v in verdicts if v.get("defect")]
        if defects:
            return max(defects, key=lambda v: v.get("confidence", 0.0))
        ok = [v for v in verdicts if "confidence" in v]
        return max(ok, key=lambda v: v.get("confidence", 0.0)) if ok else verdicts[-1]
    # pequeno: escala de treino (enche razoável) -> BASE (folga 0.2); minúsculo/distante -> folga pequena
    pad = _BASE_PAD if (bw * bh) / float(max(W * H, 1)) >= _FRAC_TINY else _ZOOM_PAD
    return JUDGES.judge(cls, img.crop(tuple(_pad_box(xy, W, H, pad))))


def analyze(image: Image.Image | None, conf: float = CONF_DEFAULT):
    """Função central da GUI. Retorna (imagem anotada, linhas da tabela, resumo)."""
    if image is None:
        return None, [], "Envie uma foto e clique em **Analisar foto**."
    if DET is None:
        return image, [], "⚠️ Modelo de detecção não encontrado nesta máquina."
    try:
        pil = image.convert("RGB")
        if max(pil.size) > 2560:  # reduz foto aberta -> foto única igual ao lote (faz o verificador pegar o defeito do V)
            pil = pil.copy(); pil.thumbnail((2560, 2560))
        W, H = pil.size
        raw = DET.detect(pil, float(conf))  # multi-escala (acha isoladores que uma única resolução perde)
        merged = _merge_same_class(raw)

        if not merged:
            # detector não localizou componente -> NÃO inventa defeito na imagem inteira
            # (gerava falso alarme em paisagem/torre distante, ex. DJI_0566). Reporta honesto.
            summary = ("## ⚠️ Não localizei um isolador com clareza\n"
                       "Não consegui localizar componentes nesta foto (provavelmente **muito distante / "
                       "panorâmica**). **Não avaliei** — revise manualmente.  \n"
                       "💡 Dica: enquadre a **cadeia de isoladores** mais de perto.")
            return pil, [], summary

        dets, rows, n_def = [], [], 0
        for cls, conf_, xy in merged:
            try:
                verdict = _judge_component(cls, xy, pil, W, H)
            except Exception as e:
                verdict = {"judge": judge_for(cls).kind, "status": f"erro ({type(e).__name__})"}
            det = {"component": cls, "det_conf": conf_, "bbox": [round(v, 1) for v in xy], **verdict}
            dets.append(det)
            n_def += user_status(det)[2]
            rows.append([comp_pt(cls), _row_status(det), f"{conf_:.0%}"])
        annotated = draw(pil, dets)
        if n_def:
            summary = (f"## 🔴 {n_def} defeito(s) encontrado(s)\n"
                       f"em {len(dets)} componente(s) analisado(s). Veja os itens em **vermelho**.")
        else:
            summary = (f"## ✅ Nenhum defeito encontrado\n"
                       f"{len(dets)} componente(s) analisado(s) — todos OK.")
        return annotated, rows, summary
    except Exception:
        traceback.print_exc()
        return image, [], "❌ Não consegui analisar esta imagem. Tente outra foto."


def reload_model():
    global _WEIGHTS, DET
    _WEIGHTS = resolve_detector_weights()
    DET = Detector(_WEIGHTS, DEVICE) if _WEIGHTS else None
    return judges_status()


def _list_images(folder: str) -> list[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif")
    p = Path(folder)
    if not p.is_dir():
        return []
    return sorted(str(x) for x in p.rglob("*") if x.is_file() and x.suffix.lower() in exts)


def analyze_batch(files, folder: str = "", conf: float = CONF_DEFAULT):
    """Processa muitas imagens (uma a uma, sem estourar memória) separando defeituosas de saudáveis.

    Generator: rende resultados parciais (streaming) e salva um relatório CSV completo. Lê de uma
    PASTA no disco (recomendado p/ milhares) ou de arquivos enviados (poucos).
    """
    import csv
    import gc
    import shutil

    if folder and folder.strip():
        paths = _list_images(folder.strip())
    else:
        paths = [str(f) for f in files] if files else []
    if not paths:
        yield ("Informe a **pasta** com as fotos (recomendado para muitas) ou envie arquivos.", [], None, None, None)
        return

    total = len(paths)
    out_dir = RUNS_DIR / "ultimo_lote_anotado"      # cada foto anotada é salva aqui (vê todas)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = RUNS_DIR / "ultimo_relatorio_lote.csv"
    GALLERY_UI = 300                                # quantas mostrar na galeria (todas ficam no disco)
    n_bad = n_ok = n_err = 0
    defect_rows, gal_bad, gal_ok = [], [], []
    fh = open(report, "w", newline="", encoding="utf-8-sig")
    writer = csv.writer(fh)
    writer.writerow(["arquivo", "situacao", "defeitos"])
    try:
        for i, path in enumerate(paths, 1):
            name = os.path.basename(path)
            try:
                img = Image.open(path).convert("RGB")
                if max(img.size) > 2560:           # downscale fotos gigantes (memória + velocidade)
                    img.thumbnail((2560, 2560))
                annotated, rows, _ = analyze(img, conf)
                defects = [f"{r[0]}: {r[1].replace('🔴 DEFEITO: ', '')}" for r in rows if "🔴" in str(r[1])]
                outp = out_dir / f"{i:05d}_{Path(name).stem}.jpg"   # salva a foto ANOTADA
                (annotated if annotated is not None else img).convert("RGB").save(outp, quality=85)
                if defects:
                    n_bad += 1
                    defect_rows.append([name, "🔴 Defeito", ", ".join(defects)])
                    if len(gal_bad) < GALLERY_UI:
                        gal_bad.append((str(outp), f"🔴 {name} — {', '.join(defects)}"))
                    writer.writerow([name, "Defeito", "; ".join(defects)])
                else:
                    n_ok += 1
                    if len(gal_ok) < GALLERY_UI:
                        gal_ok.append((str(outp), f"✅ {name}"))
                    writer.writerow([name, "Saudavel", ""])
                del img, annotated
            except Exception as e:
                n_err += 1
                writer.writerow([name, "Erro", type(e).__name__])
            if i % 50 == 0 or i == total:          # streaming + libera memória periodicamente
                gc.collect(); fh.flush()
                head = (f"### Processando… {i}/{total}  \n"
                        f"🔴 {n_bad} com defeito · ✅ {n_ok} saudáveis"
                        + (f" · ⚠️ {n_err} não lidas" if n_err else ""))
                yield head, defect_rows, gal_bad[:GALLERY_UI], None, None
    finally:
        fh.close()
    gallery = (gal_bad + gal_ok)[:GALLERY_UI]       # defeituosas primeiro, depois saudáveis
    import zipfile
    zip_path = str(RUNS_DIR / "imagens_processadas.zip")   # ZIP de TODAS as fotos anotadas (defeito + saudáveis)
    annotated_files = sorted(out_dir.glob("*.jpg"))
    if annotated_files:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in annotated_files:
                try:
                    zf.write(p, p.name)
                except Exception:
                    pass
    else:
        zip_path = None
    extra = (f"  \n🖼️ {total} fotos anotadas salvas em `{out_dir}` — "
             f"use **📥 Download** para baixar **todas** (zip).")
    if total > GALLERY_UI:
        extra += f" A galeria mostra {GALLERY_UI} (defeituosas primeiro)."
    head = (f"## ✅ Concluído — {total} imagens analisadas\n"
            f"🔴 **{n_bad} com defeito** · ✅ {n_ok} saudáveis"
            + (f" · ⚠️ {n_err} não lidas" if n_err else "") + extra)
    yield head, defect_rows, gallery, str(report), zip_path


def _whatsapp_jpg(pil_img, name="inspecao"):
    """Versão leve (reduzida + comprimida) da imagem anotada, pra compartilhar no WhatsApp."""
    import re
    import tempfile
    out = pil_img.convert("RGB").copy()
    out.thumbnail((1600, 1600))                      # reduz o lado maior p/ 1600px
    safe = re.sub(r"[^\w.-]", "_", str(name))[:60]
    p = os.path.join(tempfile.gettempdir(), f"{safe}_inspecao.jpg")
    out.save(p, quality=80, optimize=True)           # ~150-400 KB
    return p


def analyze_smart(files, folder: str = "", conf: float = CONF_DEFAULT):
    """Inteligente: 1 foto -> análise detalhada; várias fotos / pasta -> lote. Mesmo botão.

    Saídas: (resumo, tabela, galeria, csv, arquivo-p/-baixar).
    """
    if folder and folder.strip():
        paths = _list_images(folder.strip())
    else:
        paths = [str(f) for f in files] if files else []
    if not paths:
        yield "Envie uma foto, várias fotos, ou informe uma pasta.", [], None, None, None
        return
    if len(paths) == 1:                      # uma só -> análise detalhada da foto
        try:
            img = Image.open(paths[0]).convert("RGB")
        except Exception:
            yield "❌ Não consegui abrir a imagem.", [], None, None, None
            return
        annotated, rows, summary = analyze(img, conf)
        gallery = [(annotated, os.path.basename(paths[0]))] if annotated is not None else None
        dl = _whatsapp_jpg(annotated, Path(paths[0]).stem) if annotated is not None else None
        yield summary, rows, gallery, None, dl
        return
    yield from analyze_batch(paths, "", conf)  # várias -> lote (streaming + CSV + zip)


# ------------------------------------------------------------------------------ UI
def _example_images(n: int = 6) -> list[str]:
    if not DET_VAL_IMAGES.exists():
        return []
    out = []
    for p in sorted(DET_VAL_IMAGES.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            out.append(str(p))
        if len(out) >= n:
            break
    return out


def build_ui():
    import gradio as gr

    from src.gui import review

    with gr.Blocks(title="Inspeção de Isoladores", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔌 Inspeção de Cadeias de Isoladores\n"
            "Envie **uma foto** (análise detalhada) ou **várias fotos / uma pasta** (lote) — "
            "o app detecta sozinho. Procura **disco faltando, ferrugem e ninho de pássaro**."
        )
        with gr.Tabs():
            with gr.Tab("🔍 Análise"):
                with gr.Row():
                    with gr.Column(scale=4):
                        inp = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                      label="📷 Foto(s) — arraste uma ou várias")
                        folder = gr.Textbox(label="📂 …ou uma pasta no computador (para muitas fotos)",
                                            placeholder="C:\\inspecoes\\torre_123")
                        btn = gr.Button("🔍 Analisar", variant="primary", size="lg")
                    with gr.Column(scale=6):
                        out_sum = gr.Markdown("Envie foto(s) ou informe uma pasta e clique em **Analisar**.")
                        out_gal = gr.Gallery(label="🖼️ Fotos analisadas — 🔴 defeito / ✅ normal (clique p/ ampliar)",
                                             columns=3, height=520, object_fit="contain")
                        out_dl = gr.DownloadButton("📥 Download", variant="secondary")
                        out_tbl = gr.Dataframe(headers=["Item", "Situação", "Detalhe"],
                                               datatype=["str", "str", "str"], label="Detalhes", wrap=True)
                        out_csv = gr.File(label="📄 Planilha (CSV) — registro opcional", interactive=False)

                gr.Markdown("**Legenda:**  🔴 defeito   ·   ✅ sem defeito   ·   ⬜ componente localizado")

                with gr.Accordion("⚙️ Avançado (técnico)", open=False):
                    conf = gr.Slider(0.05, 0.95, value=CONF_DEFAULT, step=0.05,
                                     label="Sensibilidade do detector (padrão recomendado: 0.15)")
                    reload_btn = gr.Button("♻️ Recarregar modelo")
                    status = gr.Markdown(judges_status())

                btn.click(analyze_smart, inputs=[inp, folder, conf],
                          outputs=[out_sum, out_tbl, out_gal, out_csv, out_dl])
                reload_btn.click(reload_model, outputs=status)

            with gr.Tab("📋 Revisão das fotos reais"):
                review.build_review_tab(gr)
    return demo


def _print_models() -> None:
    import filecmp
    atual = GLASS_MODELS["atual"]
    print("Modelos do classificador de disco-faltando (use com  --model NOME):\n")
    for name, path in GLASS_MODELS.items():
        status = "ok   " if path.exists() else "FALTA"
        try:
            same = path.exists() and atual.exists() and filecmp.cmp(str(path), str(atual), shallow=False)
        except OSError:
            same = False
        tag = "  <-- carregado agora (best.pt)" if same and name != "atual" else ""
        print(f"  {name:9} [{status}]  {path}{tag}")


def main():
    import argparse

    from src.pipeline import routing

    ap = argparse.ArgumentParser(
        prog="python -m src.gui.app",
        description="GUI de inspeção de cadeias de isoladores (detector YOLO + classificadores de defeito).",
        epilog="exemplos:  python -m src.gui.app --model ft3   |   python -m src.gui.app --list-models",
    )
    ap.add_argument("--model", default="atual", choices=list(GLASS_MODELS),
                    help="classificador de disco-faltando a usar (default: atual). Veja --list-models.")
    ap.add_argument("--list-models", action="store_true",
                    help="lista os modelos de disco-faltando disponíveis (com qual está ativo) e sai")
    args = ap.parse_args()

    if args.list_models:
        _print_models()
        return

    ckpt = GLASS_MODELS[args.model]
    if not ckpt.exists():
        raise SystemExit(f"[--model {args.model}] checkpoint não encontrado: {ckpt}")
    routing.set_classifier_ckpt("glass-insulator", ckpt)
    print(f"[modelo glass] --model {args.model}  ->  {ckpt}")

    demo = build_ui()
    demo.queue()  # necessário para o streaming do lote
    demo.launch(server_name="127.0.0.1", server_port=PORT, inbrowser=False, show_error=True,
                allowed_paths=[str(RUNS_DIR)])  # permite a galeria servir as fotos anotadas do disco


if __name__ == "__main__":
    main()
