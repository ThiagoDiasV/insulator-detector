"""The Rust inspector judges a tight crop directly with the rust classifiers (reliable, unlike the
detector-first auto path). These pin the verdict formatting + threshold logic (pure)."""


def test_flags_rust_when_top_score_clears_threshold(app_module):
    md = app_module._rust_verdict_md([("vari-grip", 0.99), ("yoke suspension", 0.01)])
    assert "rust likely" in md.lower()
    assert "vari-grip" in md


def test_no_rust_when_all_scores_low(app_module):
    md = app_module._rust_verdict_md([("vari-grip", 0.10), ("yoke suspension", 0.02)])
    assert "no clear rust" in md.lower()


def test_inspect_none_prompts_for_a_crop(app_module):
    assert "crop" in app_module.inspect_rust(None).lower()
