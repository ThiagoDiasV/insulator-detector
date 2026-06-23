"""REGRESSION GUARD (real models). Pins the bug that shipped: a thin vertical chain's missing-disc
was silently lost because `_judge_component` routed thin chains to the tile/zoom path, which dilutes
the whole-chain signal. The defect is only visible when the WHOLE chain is judged at training scale
(BASE pad). If someone re-introduces the `min(bw,bh)`->`max(bw,bh)` trigger, these fail."""
import pytest
from PIL import Image

pytestmark = pytest.mark.slow


def _p(app, im):
    W, H = im.size
    return app._p_defect(app._judge_component("glass insulator", [0, 0, W, H], im, W, H))


def test_thin_missing_disc_chain_is_judged_whole_not_tiled(app_module, img, monkeypatch):
    """The exact bug: a thin chain MUST take the BASE branch — ONE whole-chain judgment — not the
    tile branch, which dilutes a missing-disc away. We count the REAL classifier calls (a spy that
    delegates to the real model, not a mock): base branch == exactly 1 call; the regressed
    max()-trigger tiles into many calls AND drops the verdict, so both assertions fail."""
    im = img("defect_vchain")
    W, H = im.size
    assert min(W, H) < app_module._TILE_MIN                    # it is a thin chain (the routing trigger)

    real_judge = app_module.JUDGES.judge
    calls = []

    def counting(component, image):
        calls.append(component)
        return real_judge(component, image)

    monkeypatch.setattr(app_module.JUDGES, "judge", counting)
    verdict = app_module._judge_component("glass insulator", [0, 0, W, H], im, W, H)

    assert len(calls) == 1                                     # judged ONCE as a whole chain, not tiled
    assert app_module._p_defect(verdict) >= 0.5               # the missing-disc IS detected (the regression)


def test_healthy_thin_chain_is_not_flagged(app_module, img):
    """The BASE-pad whole-chain judgment must NOT blanket-fire: a healthy thin chain reads ~0."""
    assert _p(app_module, img("healthy_chain")) < 0.15


def test_tile_branch_defect_still_caught(app_module, img):
    """A defect on a balanced (V-string) box routes to the TILE branch and is still caught — the fix
    didn't sacrifice the localized-missing-cap path."""
    im = img("defect_vstring")
    assert min(im.size) >= app_module._TILE_MIN                 # routes to the tile branch
    assert _p(app_module, im) >= 0.4


def test_analyze_end_to_end_flags_the_defect_tower(app_module, fixtures_dir, monkeypatch):
    """Full pipeline (detect -> merge -> judge -> summarize) on a real tower photo flags the defect."""
    monkeypatch.setattr(app_module, "DET_TILED", True)         # production config
    ann, rows, summary = app_module.analyze(Image.open(fixtures_dir / "tower_defect.jpg"),
                                            app_module.CONF_DEFAULT)
    assert "defect" in summary.lower()
    assert any("🔴" in str(r[1]) for r in rows)
    assert ann is not None
