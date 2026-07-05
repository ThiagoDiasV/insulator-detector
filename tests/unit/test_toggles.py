"""The two UI 'Detect' toggles map to sets of YOLO detector classes the analysis filters to.
Insulators -> glass/polymer strings (missing cap / disc); Rust -> the metal-hardware classes whose
classifier has a 'rust' label. Both on = union; neither = empty set (the UI then warns to pick one)."""
from src.pipeline.routing import judge_for


def test_only_insulators(app_module):
    assert app_module._classes_for_toggles(True, False) == app_module.INSULATOR_CLASSES


def test_only_rust(app_module):
    # rust ON = the legacy hardware classes PLUS the dedicated rust-detector sentinel ("rust")
    assert app_module._classes_for_toggles(False, True) == (
        app_module.RUST_CLASSES | {app_module.RUST_DETECTOR_CLASS})


def test_both_toggles_is_the_union(app_module):
    got = app_module._classes_for_toggles(True, True)
    assert got == (app_module.INSULATOR_CLASSES | app_module.RUST_CLASSES
                   | {app_module.RUST_DETECTOR_CLASS})
    assert "glass insulator" in got and "vari-grip" in got and "rust" in got


def test_rust_sentinel_is_not_a_routed_class(app_module):
    """The dedicated-detector sentinel must NOT be a routed detector class — it is judged by the
    detection itself, not by ROUTING (which has no 'rust' entry)."""
    from src.pipeline.routing import judge_for
    assert app_module.RUST_DETECTOR_CLASS not in app_module.RUST_CLASSES
    assert judge_for(app_module.RUST_DETECTOR_CLASS).kind == "none"


def test_neither_toggle_is_empty(app_module):
    assert app_module._classes_for_toggles(False, False) == set()


def test_rust_classes_route_to_a_classifier(app_module):
    """Every class behind the Rust toggle must route to a CLASSIFIER (so it can emit a rust verdict),
    never to 'none' — guards against a class-name typo that would silently detect nothing."""
    for cls in app_module.RUST_CLASSES:
        assert judge_for(cls).kind == "classifier", cls
