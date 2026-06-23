"""Real-model tests for src/classifier/predict.py — the glass-insulator defect classifier.

No mocks: loads the production checkpoint shipped in models/ (classes ['good', 'missing-cap'],
efficientnet_b0, 224px, ImageNet norm) and runs real inference on the committed fixture crops.

The load-bearing behavior is the *missing-cap signal*: a defect (missing disc) crop must read a
higher non-"good" probability than a healthy chain — that is the production signal the GUI thresholds
on. We also pin the two preprocessing branches (center-crop for ~square crops, full square-resize for
elongated insulator strings) because the production bug was a routing/preprocessing regression, and the
dict contract (label/confidence/probs/is_defect) that the pipeline downstream consumes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.classifier.predict import LoadedClassifier, load_classifier, predict

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "models" / "glass-insulator_efficientnet_b0.pt"


@pytest.fixture(scope="module")
def clf() -> LoadedClassifier:
    """Load the real glass checkpoint once (CPU, forced by conftest) for the whole module."""
    return load_classifier(CKPT, dev="cpu")


# --------------------------------------------------------------------------- load_classifier


def test_load_classifier_returns_expected_shape(clf):
    """load_classifier unpacks the checkpoint into a LoadedClassifier with the glass classes,
    both transforms built, an eval-mode CPU model — the exact contract predict() relies on."""
    assert isinstance(clf, LoadedClassifier)
    # classes come straight from the checkpoint, order preserved (idx 0 == 'good').
    assert clf.classes == ["good", "missing-cap"]
    assert clf.device == "cpu"
    assert isinstance(clf.model, torch.nn.Module)
    assert clf.model.training is False                       # .eval() was applied
    # head must match the 2 checkpoint classes (not the default timm 1000-way head).
    assert clf.model.num_classes == 2
    # both transforms are real Compose pipelines; the square one is what preserves elongated crops.
    assert isinstance(clf.transform, transforms.Compose)
    assert isinstance(clf.transform_square, transforms.Compose)
    # model params actually live on CPU (no leaked CUDA tensors).
    assert next(clf.model.parameters()).device.type == "cpu"


def test_load_classifier_transforms_emit_normalized_224_tensor(clf):
    """Both transforms must yield a 3x224x224 float tensor (img_size from the ckpt) — the shape the
    efficientnet_b0 stem expects. Pins that Resize/CenterCrop/ToTensor were wired with the ckpt size."""
    probe = Image.new("RGB", (640, 120), (123, 200, 50))     # elongated, arbitrary content
    for tf in (clf.transform, clf.transform_square):
        t = tf(probe)
        assert t.shape == (3, 224, 224)
        assert t.dtype == torch.float32
    # Normalize subtracts a positive mean from ToTensor's [0,1] range, so some values go negative.
    assert float(clf.transform_square(probe).min()) < 0.0


def test_load_classifier_accepts_str_path(clf):
    """ckpt_path is typed str | Path; loading via a plain string must produce the same classes
    (the CLI passes a string). Guards the os-path/str handling in torch.load."""
    clf_via_str = load_classifier(str(CKPT), dev="cpu")
    assert clf_via_str.classes == clf.classes
    assert clf_via_str.model.num_classes == 2


# --------------------------------------------------------------------------- predict: contract


def test_predict_dict_contract_is_internally_consistent(clf, img):
    """predict() returns label/confidence/probs/is_defect with the documented invariants:
    probs is a per-class distribution summing to 1, confidence == probs[label] == max prob,
    and is_defect is exactly (label != 'good'). These are the fields the pipeline reads."""
    out = predict(clf, img("healthy_chain"))

    assert set(out) == {"label", "confidence", "probs", "is_defect"}
    assert out["label"] in clf.classes
    assert set(out["probs"]) == set(clf.classes)             # one prob per class, keyed by name

    # softmax distribution: each in [0,1], sums to 1.
    for p in out["probs"].values():
        assert 0.0 <= p <= 1.0
    assert sum(out["probs"].values()) == pytest.approx(1.0, abs=1e-5)

    # confidence is the winning class's prob, and the winner is the argmax.
    assert out["confidence"] == pytest.approx(out["probs"][out["label"]], abs=1e-6)
    assert out["confidence"] == pytest.approx(max(out["probs"].values()), abs=1e-6)

    # is_defect line: True iff label is not 'good'.
    assert out["is_defect"] == (out["label"] != "good")


def test_predict_is_deterministic(clf, img):
    """CPU inference is seeded/deterministic (the whole reason conftest forces CPU): two calls on the
    same crop must give bit-identical probs. The shipped production bug was a run-to-run flip."""
    a = predict(clf, img("defect_vchain"))
    b = predict(clf, img("defect_vchain"))
    assert a["probs"] == b["probs"]
    assert a["label"] == b["label"]


# --------------------------------------------------------------------------- predict: the signal


def test_defect_crop_reads_higher_missing_cap_than_healthy(clf, img):
    """THE load-bearing assertion: the missing-cap (defect) crop must score a strictly higher
    non-'good' probability than the healthy chain. This is the signal the GUI thresholds on; if it
    inverts, defects silently pass as OK (the exact class of regression this repo guards)."""
    defect = predict(clf, img("defect_vchain"))
    healthy = predict(clf, img("healthy_chain"))

    p_defect_bad = defect["probs"]["missing-cap"]
    p_healthy_bad = healthy["probs"]["missing-cap"]

    assert p_defect_bad > p_healthy_bad                      # defect signal > healthy signal
    # and the verdicts land on opposite sides: defect flagged, healthy clean.
    assert defect["is_defect"] is True and defect["label"] == "missing-cap"
    assert healthy["is_defect"] is False and healthy["label"] == "good"
    # the gap is decisive, not marginal noise.
    assert p_defect_bad - p_healthy_bad > 0.3


# --------------------------------------------------------------------------- predict: input branches


def test_predict_accepts_path_and_str_inputs(clf, fixtures_dir):
    """predict() takes Image | str | Path. Passing the path (str and Path) must open the file and
    match passing the already-opened PIL image — covers the `not isinstance(image, Image.Image)`
    branch and the os-path open(). The pipeline calls it both ways."""
    p = fixtures_dir / "healthy_chain.jpg"
    from_pil = predict(clf, Image.open(p).convert("RGB"))
    from_path = predict(clf, p)
    from_str = predict(clf, str(p))

    assert from_path["probs"] == from_pil["probs"]
    assert from_str["probs"] == from_pil["probs"]


def test_predict_converts_non_rgb_input(clf, img):
    """A grayscale ('L') PIL image must be RGB-converted inside predict (the `.convert('RGB')` line),
    not crash on the 1-channel efficientnet stem. We prove the convert ran by matching predict on the
    'L' image to predict on a hand-converted RGB copy (same 3-channel tensor -> identical probs)."""
    gray = img("defect_vchain").convert("L")
    assert gray.mode == "L"
    out = predict(clf, gray)
    assert set(out["probs"]) == {"good", "missing-cap"}      # ran cleanly through the 3-class head
    assert out["label"] in clf.classes
    # predict's internal .convert('RGB') == doing it ourselves first.
    same = predict(clf, gray.convert("RGB"))
    assert out["probs"] == same["probs"]


# --------------------------------------------------------------------------- predict: preprocessing routing


def test_elongated_crop_takes_square_transform_branch(clf):
    """An elongated crop (aspect > 1.3) must route to transform_square (resize whole thing) so the
    string ends aren't lost to a center crop. We prove the branch by comparing predict's probs to a
    hand-applied square transform — they match — and that they DIFFER from the center-crop transform."""
    # Content that differs along the long axis: a center crop discards the colored end-thirds, while
    # the square resize keeps them — so the two transforms genuinely diverge (not a uniform alias).
    strip = Image.new("RGB", (640, 100), (40, 90, 160))      # aspect 6.4 > 1.3 -> square branch
    end_w = 220
    for x0, col in ((0, (240, 10, 10)), (640 - end_w, (10, 240, 10))):
        strip.paste(Image.new("RGB", (end_w, 100), col), (x0, 0))
    out = predict(clf, strip)

    def _probs_with(tf):
        x = tf(strip).unsqueeze(0).to(clf.device)
        with torch.no_grad():
            logits = clf.model(x)
        return torch.softmax(logits.float(), 1)[0].cpu().numpy()

    square = _probs_with(clf.transform_square)
    center = _probs_with(clf.transform)

    got = [out["probs"][c] for c in clf.classes]
    assert got == pytest.approx(list(square), abs=1e-5)      # predict used the square transform
    # a uniform strip would alias the two transforms; assert the branch actually mattered.
    assert got != pytest.approx(list(center), abs=1e-3)


def test_square_crop_takes_center_crop_branch(clf):
    """A ~square crop (aspect <= 1.3) must route to the default center-crop transform (training
    parity), NOT the square one. Proven by matching predict's probs to the center-crop transform."""
    sq = Image.new("RGB", (300, 280), (200, 60, 60))         # aspect ~1.07 <= 1.3 -> center branch
    out = predict(clf, sq)

    x = clf.transform(sq).unsqueeze(0).to(clf.device)
    with torch.no_grad():
        logits = clf.model(x)
    center = torch.softmax(logits.float(), 1)[0].cpu().numpy()

    got = [out["probs"][c] for c in clf.classes]
    assert got == pytest.approx(list(center), abs=1e-5)


def test_square_transform_disabled_falls_back_to_center(clf, img):
    """When transform_square is None (the `clf.transform_square is not None` guard), even an elongated
    crop must use the center-crop transform — guards the None short-circuit in the routing condition."""
    no_square = LoadedClassifier(model=clf.model, classes=clf.classes, transform=clf.transform,
                                 device=clf.device, transform_square=None)
    strip = img("defect_vstring")                            # a real elongated-ish crop
    out = predict(no_square, strip)

    x = clf.transform(strip.convert("RGB")).unsqueeze(0).to(clf.device)
    with torch.no_grad():
        logits = clf.model(x)
    center = torch.softmax(logits.float(), 1)[0].cpu().numpy()
    assert [out["probs"][c] for c in clf.classes] == pytest.approx(list(center), abs=1e-5)


# --------------------------------------------------------------------------- main / CLI


def test_main_parses_args_and_prints_prediction_json(tmp_path, img, monkeypatch, capsys):
    """main() must parse --ckpt/--image from argv, load the classifier, run predict, and print the
    full dict contract as JSON. Driven in-process (patched argv) so every line of main() executes —
    the argparse setup, load, and json.dumps print path."""
    crop = tmp_path / "crop.jpg"
    img("defect_vchain").save(crop)

    monkeypatch.setattr(sys, "argv",
                        ["predict.py", "--ckpt", str(CKPT), "--image", str(crop)])
    from src.classifier import predict as predict_mod
    predict_mod.main()

    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"label", "confidence", "probs", "is_defect"}
    assert payload["label"] in ("good", "missing-cap")
    assert payload["is_defect"] == (payload["label"] != "good")
    # the saved defect crop should flag (sanity that main ran predict on the right image).
    assert payload["probs"]["missing-cap"] > payload["probs"]["good"]


def test_main_entrypoint_runs_as_module(tmp_path, img):
    """Smoke the real `python -m src.classifier.predict` __main__ entrypoint (the documented CLI) in a
    subprocess: exits 0 and emits valid prediction JSON. Complements the in-process main() test by
    exercising the `if __name__ == '__main__'` guard the way an operator actually invokes it."""
    crop = tmp_path / "crop.jpg"
    img("defect_vchain").save(crop)

    proc = subprocess.run(
        [sys.executable, "-m", "src.classifier.predict", "--ckpt", str(CKPT), "--image", str(crop)],
        cwd=str(ROOT), capture_output=True, text=True,
        env={**os.environ, "GUI_DEVICE": "cpu", "DET_DEVICE": "cpu"},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert set(payload) == {"label", "confidence", "probs", "is_defect"}
    assert payload["is_defect"] == (payload["label"] != "good")
