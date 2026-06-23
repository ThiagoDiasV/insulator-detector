"""Unit tests for the pure helpers living in the ROOT analysis/export scripts.

Three of the target scripts (``metrics_production.py``, ``analyze_towers.py``,
``extract_real_crops.py``) execute their full analysis at *import time* — they read
``runs/*.csv``, look at ``sys.argv``, print to a cp1252 console (which raises
``UnicodeEncodeError`` on the unicode arrow), and ``extract_real_crops`` even does
filesystem writes. Importing them as-is under pytest is therefore unsafe/non-deterministic.

To test the GENUINE function objects (not reimplementations) without triggering those
side effects, ``_load_funcs`` parses the real source with ``ast`` and execs ONLY the
``import`` statements, the requested ``def`` nodes, and literal-only top-level constant
assignments (e.g. ``_BASE_PAD, _ZOOM_PAD, _FRAC_TINY, _TILE_MIN = 0.2, 0.05, 0.04, 450``).
Any assignment whose value contains a call/name/attribute (the CSV reads, the ``Path``
math, the ``sys.argv`` access) is skipped. The bytecode that runs is the script's own
source for those functions — so the asserted values pin the scripts' real behaviour.

The two scripts that are import-safe (``measure_real.py`` — pure ``p_defect`` plus a model
load guarded function, and ``export_defects.py`` — ``collect``/``_read`` with ``main`` under
``__main__``) are imported normally, exactly as the task allows.

Every expected value below is hand-derived from the formula / spec, never read back from
the function under test.
"""
from __future__ import annotations

import ast
from math import sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repo root: C:\insulator-detector


# --------------------------------------------------------------------------- #
# helper: extract real function objects from a side-effecting script, safely    #
# --------------------------------------------------------------------------- #
def _is_literal(node: ast.AST) -> bool:
    """A value expression built solely from constants / literal containers / operators."""
    for n in ast.walk(node):
        if isinstance(n, (ast.Call, ast.Name, ast.Attribute, ast.Subscript, ast.comprehension)):
            return False
    return True


def _load_funcs(filename: str, names: set[str], inject: dict | None = None) -> dict:
    """Exec only the imports, literal constants and requested defs from ``filename``.

    Returns the namespace; the function objects in it are compiled from the script's
    own source lines, so they behave identically to the deployed code.
    """
    inject = inject or {}
    src = (ROOT / filename).read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and _is_literal(node.value):
            # Don't let a literal default (e.g. ``by_photo = {}``) clobber an injected global.
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & inject.keys():
                continue
            keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    ns: dict = dict(inject)
    exec(compile(module, str(ROOT / filename), "exec"), ns)  # noqa: S102 (trusted local source)
    missing = names - ns.keys()
    assert not missing, f"failed to extract {missing} from {filename}"
    return ns


# Reference Wilson score interval (independent re-implementation for cross-checking).
def _wilson_ref(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# --------------------------------------------------------------------------- #
# metrics_production.py : wilson / pct / pf / glass_rows                         #
# --------------------------------------------------------------------------- #
_MP = _load_funcs("metrics_production.py", {"wilson", "pct", "pf", "glass_rows"})
wilson = _MP["wilson"]
pct = _MP["pct"]
pf = _MP["pf"]


def test_wilson_zero_successes_lower_is_zero():
    """wilson(0,n): the analytic lower bound is exactly 0 and upper is the known 0.2775 for n=10."""
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775401687666166, abs=1e-12)


def test_wilson_all_successes_upper_is_one():
    """wilson(n,n): upper bound clamps to exactly 1.0 and lower is the known 0.7225 for n=10."""
    lo, hi = wilson(10, 10)
    assert hi == 1.0
    assert lo == pytest.approx(0.7224598312333834, abs=1e-12)


def test_wilson_two_of_ten_exact_bounds():
    """wilson(2,10) matches the hand-computed Wilson interval [0.05668, 0.50984] (z=1.96)."""
    lo, hi = wilson(2, 10)
    assert lo == pytest.approx(0.056680947980693314, abs=1e-12)
    assert hi == pytest.approx(0.5098431532792765, abs=1e-12)


def test_wilson_half_is_symmetric_about_half():
    """wilson(5,10): p=0.5 so the interval is symmetric — bounds sum to 1.0 and straddle 0.5."""
    lo, hi = wilson(5, 10)
    assert lo + hi == pytest.approx(1.0, abs=1e-12)
    assert lo < 0.5 < hi
    assert lo == pytest.approx(0.23658959361548731, abs=1e-12)


def test_wilson_bounds_always_in_unit_interval():
    """Across mixed (k,n) the returned bounds stay within [0,1] and lower<=upper."""
    for k, n in [(0, 1), (1, 1), (1, 100), (3, 7), (50, 50), (0, 1000)]:
        lo, hi = wilson(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_wilson_n_zero_returns_zero_zero():
    """Empty denominator is a documented guard: wilson(0,0) -> (0.0, 0.0), no ZeroDivision."""
    assert wilson(0, 0) == (0.0, 0.0)


def test_wilson_custom_z_widens_interval():
    """A larger z (2.576, ~99%) yields a strictly wider interval than the default 1.96 (~95%)."""
    lo95, hi95 = wilson(2, 10, 1.96)
    lo99, hi99 = wilson(2, 10, 2.576)
    assert lo99 < lo95 and hi99 > hi95
    assert lo99 == pytest.approx(0.040127510269208244, abs=1e-12)
    assert hi99 == pytest.approx(0.5992040123480716, abs=1e-12)


def test_wilson_matches_independent_reference():
    """wilson equals an independent re-derivation of the score-interval formula."""
    for k, n in [(0, 10), (2, 10), (5, 10), (10, 10), (1, 100), (3, 7)]:
        assert wilson(k, n) == pytest.approx(_wilson_ref(k, n), abs=1e-12)


def test_pct_rounds_to_whole_percent():
    """pct formats a [0,1] fraction as a 0-dp percent string."""
    assert pct(0.5) == "50%"
    assert pct(0.0) == "0%"
    assert pct(1.0) == "100%"


def test_pct_uses_banker_independent_half_up_rounding():
    """pct uses Python f-string .0f rounding: 0.666 -> '67%', 0.054 -> '5%'."""
    assert pct(0.666) == "67%"
    assert pct(0.054) == "5%"
    assert pct(0.004) == "0%"


def test_pf_parses_numeric_strings():
    """pf converts a numeric string to float."""
    assert pf("1.5") == 1.5
    assert pf("0") == 0.0
    assert pf("-3") == -3.0


def test_pf_none_and_empty_become_none():
    """pf maps None and '' to None (the 'no score recorded' sentinel)."""
    assert pf(None) is None
    assert pf("") is None


def test_pf_unparseable_becomes_none():
    """pf swallows ValueError on garbage like 'abc' and returns None, not a crash."""
    assert pf("abc") is None


def test_glass_rows_filters_by_component_prefix():
    """glass_rows keeps only rows whose component starts with 'glass insulator' for the key."""
    by_photo = {
        "p1.jpg": [
            {"component": "glass insulator", "label": "good"},
            {"component": "glass insulator (whole image)", "label": "missing-cap"},
            {"component": "polymer insulator", "label": "good"},
            {"component": "tower", "label": ""},
        ],
        "p2.jpg": [{"component": "glass insulator", "label": "x"}],
    }
    gr = _load_funcs("metrics_production.py", {"glass_rows"}, inject={"by_photo": by_photo})["glass_rows"]
    rows = gr("p1.jpg")
    assert [r["label"] for r in rows] == ["good", "missing-cap"]
    assert all(r["component"].startswith("glass insulator") for r in rows)


def test_glass_rows_missing_key_returns_empty():
    """glass_rows on an unknown photo key returns [] (the .get default), not KeyError."""
    gr = _load_funcs("metrics_production.py", {"glass_rows"}, inject={"by_photo": {}})["glass_rows"]
    assert gr("nope.jpg") == []


# --------------------------------------------------------------------------- #
# analyze_towers.py : wil  (same Wilson math, int guard, returns ints on n==0)   #
# --------------------------------------------------------------------------- #
_AT = _load_funcs("analyze_towers.py", {"wil"})
wil = _AT["wil"]


def test_wil_matches_wilson_for_decided_counts():
    """analyze_towers.wil reproduces the same Wilson interval as metrics_production.wilson."""
    for k, n in [(2, 10), (5, 10), (10, 10), (0, 10), (1, 100)]:
        assert wil(k, n) == pytest.approx(_wilson_ref(k, n), abs=1e-12)


def test_wil_two_of_ten_exact():
    """wil(2,10) == hand-computed [0.05668, 0.50984]."""
    lo, hi = wil(2, 10)
    assert lo == pytest.approx(0.056680947980693314, abs=1e-12)
    assert hi == pytest.approx(0.5098431532792765, abs=1e-12)


def test_wil_n_zero_returns_int_zeros():
    """wil(0,0) short-circuits to the integer tuple (0, 0) — its empty-denominator guard."""
    assert wil(0, 0) == (0, 0)


def test_wil_all_success_clamps_upper_to_one():
    """wil(7,7): perfect recall clamps the upper bound to exactly 1.0."""
    lo, hi = wil(7, 7)
    assert hi == 1.0
    assert 0.0 < lo < 1.0


# --------------------------------------------------------------------------- #
# extract_real_crops.py : _pad_box / _tiles / _pad_for                           #
# --------------------------------------------------------------------------- #
_ER = _load_funcs("extract_real_crops.py", {"_pad_box", "_tiles", "_pad_for"})
_pad_box = _ER["_pad_box"]
_tiles = _ER["_tiles"]
_pad_for = _ER["_pad_for"]


def test_pad_box_expands_by_margin_fraction():
    """_pad_box grows the box by m*width/m*height on each side (interior box, no clamping)."""
    # box 100x100 at (100,100)-(200,200); m=0.2 -> 20px each side
    assert _pad_box((100, 100, 200, 200), 1000, 1000, 0.2) == [80.0, 80.0, 220.0, 220.0]


def test_pad_box_clamps_to_image_bounds():
    """_pad_box never returns coords outside [0,W]x[0,H] even when the padded box would overflow."""
    # box hugging the top-left and bottom-right corners; padding must clamp to 0 and W/H
    out = _pad_box((0, 0, 50, 50), 60, 60, 1.0)  # bw=bh=50, m=1 -> would go -50..100
    assert out == [0, 0, 60, 60]  # lower clamps to 0 (max), upper clamps to W=H=60 (min)


def test_pad_for_large_box_uses_zoom_pad_and_tiles_flag():
    """_pad_for: min side >= _TILE_MIN(450) -> (_ZOOM_PAD 0.05, large=True) so the caller tiles it."""
    assert _pad_for((0, 0, 500, 500), 2000, 2000) == (0.05, True)


def test_pad_for_medium_box_uses_base_pad_no_tiles():
    """_pad_for: small side but area fraction >= _FRAC_TINY(0.04) -> (_BASE_PAD 0.2, False)."""
    # 400x400 in 1000x1000 -> min side 400 (<450) but area frac 0.16 (>=0.04)
    assert _pad_for((0, 0, 400, 400), 1000, 1000) == (0.2, False)


def test_pad_for_tiny_box_uses_zoom_pad_no_tiles():
    """_pad_for: tiny box (area fraction < _FRAC_TINY) -> (_ZOOM_PAD 0.05, False)."""
    # 100x100 in 2000x2000 -> min side 100 (<450), area frac 0.0025 (<0.04)
    assert _pad_for((0, 0, 100, 100), 2000, 2000) == (0.05, False)


def test_pad_for_boundary_min_side_exactly_tile_min():
    """Boundary: min side == _TILE_MIN(450) satisfies the '>=' -> large=True branch."""
    assert _pad_for((0, 0, 450, 450), 2000, 2000) == (0.05, True)


def test_tiles_single_pixel_image_yields_only_full_tiles():
    """_tiles on a 1x1 image still produces one tile per (frac) pass — 2 passes -> 2 tiles, all 1x1."""
    from PIL import Image
    tiles = _tiles(Image.new("RGB", (1, 1)))
    assert len(tiles) == 2  # the two frac passes, each immediately breaks (x+tw>=w, y+th>=h)
    assert all(t.size == (1, 1) for t in tiles)


def test_tiles_grid_count_for_known_size():
    """_tiles on a 100x80 crop yields the exact sliding-window tile count derived from the fracs.

    Pass 1 frac=0.5 stride=0.25: tw=50,th=40,sx=25,sy=20.
      x: 0,25,50 -> stop when 50+50>=100 (after x=50) => xs {0,25,50} = 3
      y: 0,20,40 -> stop when 40+40>=80 (after y=40) => ys {0,20,40} = 3  -> 9 tiles
    Pass 2 frac=0.34 stride=0.17: tw=34,th=27,sx=17,sy=13.
      x: 0,17,...,68 then 68+34=102>=100 stop -> {0,17,34,51,68} = 5
      y: 0,13,26,39,52 then 52+27=79<80 -> next 65, 65+27=92>=80 stop -> {0,13,26,39,52,65} = 6 -> 30 tiles
    total = 9 + 30 = 39.
    """
    from PIL import Image
    tiles = _tiles(Image.new("RGB", (100, 80)))
    assert len(tiles) == 39


def test_tiles_pieces_never_exceed_crop():
    """Every emitted tile is clipped to the crop — no tile extends past width/height."""
    from PIL import Image
    crop = Image.new("RGB", (123, 77))
    for t in _tiles(crop):
        assert t.size[0] <= 123 and t.size[1] <= 77
        assert t.size[0] >= 1 and t.size[1] >= 1


# --------------------------------------------------------------------------- #
# measure_real.py : p_defect (import is safe; module loads src.gui.app models)   #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def p_defect():
    """The real p_defect from measure_real (importing the module loads the GUI models once)."""
    import measure_real
    return measure_real.p_defect


def test_p_defect_from_probs_is_one_minus_good(p_defect):
    """probs dict present -> exact 1 - p(good), rounded to 4 dp."""
    assert p_defect({"probs": {"good": 0.3, "bad": 0.7}}) == 0.7


def test_p_defect_probs_missing_good_treated_as_zero(p_defect):
    """probs dict without a 'good' key -> good defaults to 0.0 so p_defect == 1.0."""
    assert p_defect({"probs": {"bad": 0.7}}) == 1.0


def test_p_defect_empty_probs_falls_through_to_confidence(p_defect):
    """An EMPTY probs dict is falsy -> falls through to the confidence branch."""
    assert p_defect({"probs": {}, "confidence": 0.6, "defect": True}) == 0.6


def test_p_defect_confidence_when_defect_true(p_defect):
    """No probs, defect True -> p_defect is the raw confidence."""
    assert p_defect({"confidence": 0.8, "defect": True}) == 0.8


def test_p_defect_confidence_when_defect_false(p_defect):
    """No probs, defect falsy -> p_defect is 1 - confidence (good-class confidence inverted)."""
    assert p_defect({"confidence": 0.8, "defect": False}) == pytest.approx(0.2, abs=1e-9)
    assert p_defect({"confidence": 0.8}) == pytest.approx(0.2, abs=1e-9)  # missing 'defect' is falsy


def test_p_defect_confidence_none_returns_none(p_defect):
    """confidence explicitly None and no probs -> None (no score available)."""
    assert p_defect({"confidence": None}) is None


def test_p_defect_no_fields_returns_none(p_defect):
    """Empty verdict -> None: no probs, confidence absent (treated as None)."""
    assert p_defect({}) is None


def test_p_defect_rounds_to_four_decimals(p_defect):
    """Result is rounded to 4 dp: good=0.123456 -> 1-0.123456=0.876544 -> 0.8765."""
    assert p_defect({"probs": {"good": 0.123456}}) == 0.8765


# --------------------------------------------------------------------------- #
# export_defects.py : collect (import safe; main() guarded by __main__)          #
# --------------------------------------------------------------------------- #
def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_collect_picks_review_defects_case_insensitive(tmp_path, monkeypatch):
    """collect pulls labels rows whose verdict CONTAINS 'has defect' (any case), tags source='review'."""
    import export_defects
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_csv(
        runs / "labels.csv",
        ["file", "folder", "model_alarmed", "verdict", "defects", "note"],
        [
            {"file": "a.jpg", "folder": "T7", "model_alarmed": "1",
             "verdict": "\U0001f534 Has defect", "defects": "missing-cap", "note": "broken"},
            {"file": "b.jpg", "folder": "T7", "model_alarmed": "0",
             "verdict": "HAS DEFECT (manual)", "defects": "", "note": ""},          # case-insensitive hit
            {"file": "c.jpg", "folder": "T8", "model_alarmed": "0",
             "verdict": "✅ OK", "defects": "", "note": "fine"},                  # not a defect
            {"file": "d.jpg", "folder": "T8", "model_alarmed": "0",
             "verdict": "", "defects": "", "note": ""},                              # empty verdict
        ],
    )
    _write_csv(runs / "feedback.csv",
               ["file", "model_said", "engineer_says", "defect_types", "note"], [])
    monkeypatch.setattr(export_defects, "RUNS", runs)

    got = export_defects.collect()
    assert got == [
        ("T7", "a.jpg", "review", "missing-cap", "broken"),
        ("T7", "b.jpg", "review", "", ""),
    ]


def test_collect_picks_feedback_defects_exact_match(tmp_path, monkeypatch):
    """collect pulls feedback rows where engineer_says strips/lowercases to exactly 'defect'.

    Folder is '' for feedback rows; defect_type comes from defect_types, note from note.
    'OK' / 'not a defect' must NOT be collected.
    """
    import export_defects
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_csv(runs / "labels.csv",
               ["file", "folder", "model_alarmed", "verdict", "defects", "note"], [])
    _write_csv(
        runs / "feedback.csv",
        ["file", "model_said", "engineer_says", "defect_types", "note"],
        [
            {"file": "x.jpg", "model_said": "OK (normal)", "engineer_says": "  Defect ",   # spaces + case
             "defect_types": "missing disc", "note": "bottom disc"},
            {"file": "y.jpg", "model_said": "defect", "engineer_says": "ok",                # engineer disagrees
             "defect_types": "", "note": "false alarm"},
            {"file": "z.jpg", "model_said": "OK", "engineer_says": "not a defect",          # contains 'defect' but != 'defect'
             "defect_types": "", "note": ""},
        ],
    )
    monkeypatch.setattr(export_defects, "RUNS", runs)

    got = export_defects.collect()
    assert got == [("", "x.jpg", "feedback", "missing disc", "bottom disc")]


def test_collect_combines_both_sources_and_handles_missing_fields(tmp_path, monkeypatch):
    """collect concatenates review then feedback defects; missing folder/defects/note default to ''."""
    import export_defects
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_csv(
        runs / "labels.csv",
        ["file", "verdict"],  # no folder/defects/note columns -> .get() defaults to ''
        [{"file": "a.jpg", "verdict": "has defect"}],
    )
    _write_csv(
        runs / "feedback.csv",
        ["file", "engineer_says"],  # no defect_types/note -> '' via the `or ''`
        [{"file": "b.jpg", "engineer_says": "defect"}],
    )
    monkeypatch.setattr(export_defects, "RUNS", runs)

    got = export_defects.collect()
    assert got == [
        ("", "a.jpg", "review", "", ""),
        ("", "b.jpg", "feedback", "", ""),
    ]


def test_collect_missing_csv_files_yield_empty(tmp_path, monkeypatch):
    """collect returns [] when neither labels.csv nor feedback.csv exists (._read guards os errors)."""
    import export_defects
    runs = tmp_path / "runs"
    runs.mkdir()  # intentionally empty
    monkeypatch.setattr(export_defects, "RUNS", runs)
    assert export_defects.collect() == []
