"""Pure geometry: box overlap, padding/clamping, same-class merging, tiling.
These underpin detection post-processing; the merge logic in particular shapes which chain the
classifier sees, so its behavior is load-bearing."""
from PIL import Image

import src.gui.app as app


# --------------------------------------------------------------------- _overlap
def test_overlap_true_when_boxes_intersect():
    assert app._overlap([0, 0, 10, 10], [5, 5, 15, 15]) is True


def test_overlap_false_when_only_touching_edges():
    # strict '>' : sharing an edge is NOT an overlap
    assert app._overlap([0, 0, 10, 10], [10, 0, 20, 10]) is False


def test_overlap_false_when_disjoint():
    assert app._overlap([0, 0, 10, 10], [20, 20, 30, 30]) is False


def test_overlap_true_when_one_contains_other():
    assert app._overlap([0, 0, 100, 100], [40, 40, 60, 60]) is True


# --------------------------------------------------------------------- _pad_box
def test_pad_box_adds_margin_proportional_to_box_size():
    # box 20x40, margin 0.1 -> +2 in x, +4 in y on each side
    assert app._pad_box([10, 10, 30, 50], 100, 100, 0.1) == [8, 6, 32, 54]


def test_pad_box_clamps_to_zero_on_the_low_side():
    assert app._pad_box([0, 0, 10, 10], 100, 100, 1.0) == [0, 0, 20, 20]


def test_pad_box_clamps_to_image_bounds_on_the_high_side():
    assert app._pad_box([90, 90, 100, 100], 100, 100, 1.0) == [80, 80, 100, 100]


def test_pad_box_zero_margin_is_identity():
    assert app._pad_box([5, 6, 7, 8], 100, 100, 0.0) == [5, 6, 7, 8]


# ------------------------------------------------------------- _merge_same_class
def test_merge_unions_two_overlapping_same_class_boxes():
    items = [("glass", 0.6, [0, 0, 10, 10]), ("glass", 0.9, [5, 5, 20, 20])]
    out = app._merge_same_class(items)
    assert len(out) == 1
    cls, conf, box = out[0]
    assert cls == "glass"
    assert conf == 0.9                       # max confidence of the cluster
    assert box == [0, 0, 20, 20]             # union of the two boxes


def test_merge_keeps_non_overlapping_boxes_separate():
    items = [("glass", 0.6, [0, 0, 10, 10]), ("glass", 0.9, [50, 50, 60, 60])]
    out = app._merge_same_class(items)
    assert len(out) == 2


def test_merge_never_merges_different_classes_even_if_overlapping():
    items = [("glass", 0.6, [0, 0, 10, 10]), ("polymer", 0.9, [1, 1, 9, 9])]
    out = app._merge_same_class(items)
    assert len(out) == 2
    assert {c for c, _, _ in out} == {"glass", "polymer"}


def test_merge_is_transitive_via_a_bridge_box():
    # A and C do not overlap, but B overlaps both -> all three collapse into one
    items = [
        ("glass", 0.5, [0, 0, 10, 10]),     # A
        ("glass", 0.7, [8, 0, 22, 10]),     # B bridges A and C
        ("glass", 0.6, [20, 0, 30, 10]),    # C
    ]
    out = app._merge_same_class(items)
    assert len(out) == 1
    _, conf, box = out[0]
    assert conf == 0.7
    assert box == [0, 0, 30, 10]


def test_merge_empty_input_returns_empty():
    assert app._merge_same_class([]) == []


# --------------------------------------------------------------------- _tiles
def test_tiles_returns_subcrops_within_bounds():
    crop = Image.new("RGB", (200, 200))
    tiles = app._tiles(crop)
    assert len(tiles) > 1
    for t in tiles:
        tw, th = t.size
        assert 0 < tw <= 200 and 0 < th <= 200


def test_tiles_cover_smaller_regions_than_the_whole_crop():
    crop = Image.new("RGB", (300, 300))
    tiles = app._tiles(crop)
    # the largest fraction is 0.5 -> no single tile spans the full crop
    assert all(t.size[0] < 300 or t.size[1] < 300 for t in tiles)
