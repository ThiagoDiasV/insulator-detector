"""Crop-dataset plumbing: frame grouping (anti-leakage key), component spec lookup,
and the disk-decoupled CropDataset accessors.

These are the pieces the split/training code trusts WITHOUT touching the disk: the frame
key decides what may cross train/val (a wrong key = data leakage = inflated metrics), and
class_counts/labels/groups feed the stratified, group-aware splitter. So their exact values
are load-bearing. No image __getitem__ here (that needs real files); covered by integration.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import src.common.datasets as datasets
from src.common.datasets import (
    ComponentSpec,
    CropDataset,
    Sample,
    get_spec,
    parse_frame_group,
)


# ----------------------------------------------------------- parse_frame_group
# Expected keys are hand-derived from the two regexes in the source:
#   _FRAME_RE = (\d{2}-\d{2}-\d{4})[_ ]?DJI[_-]?(\d+)  -> "{date}_DJI_{num}"
#   _DJI_RE   = DJI[_-]?(\d+)                          -> "DJI_{num}"
# fall-through returns the filename unchanged.

def test_parse_frame_group_bare_dji_underscore():
    """A plain DJI_xxxx name (no date) keeps its number verbatim under the DJI_ key."""
    assert parse_frame_group("DJI_0123.jpg") == "DJI_0123"


def test_parse_frame_group_bare_dji_no_separator():
    """DJI with no separator before the digits still parses (DJI[_-]? is optional)."""
    assert parse_frame_group("DJI0001.jpeg") == "DJI_0001"


def test_parse_frame_group_dated_underscore_separator():
    """A dated crop yields '{date}_DJI_{num}', the date being what disambiguates flights."""
    assert parse_frame_group("15-03-2024_DJI_0042.jpg") == "15-03-2024_DJI_0042"


def test_parse_frame_group_dated_space_and_dash_normalized():
    """Date+space then 'DJI-0042' normalizes to the SAME key as the underscore form."""
    # pins the separator-insensitivity: '15-03-2024 DJI-0042' must collide with the
    # underscore variant so the two near-duplicate crops never split across train/val.
    assert (
        parse_frame_group("15-03-2024 DJI-0042.png")
        == parse_frame_group("15-03-2024_DJI_0042.jpg")
        == "15-03-2024_DJI_0042"
    )


def test_parse_frame_group_dated_no_separator():
    """The optional [_ ] between date and DJI means '15-03-2024DJI0042' also groups by date."""
    assert parse_frame_group("15-03-2024DJI0042.jpg") == "15-03-2024_DJI_0042"


def test_parse_frame_group_dji_dash_short_number_not_zero_padded():
    """Single-digit DJI numbers are NOT zero-padded; the raw capture is used."""
    assert parse_frame_group("random_crop_DJI-7.jpg") == "DJI_7"


def test_parse_frame_group_no_marker_returns_filename_identity():
    """With neither a date nor a DJI token, the whole filename is the fallback group key."""
    assert parse_frame_group("no_marker_here.jpg") == "no_marker_here.jpg"


def test_parse_frame_group_empty_string_returns_empty():
    """Empty input has no match -> the (empty) string is returned unchanged."""
    assert parse_frame_group("") == ""


def test_parse_frame_group_dated_takes_precedence_over_bare_dji():
    """When a date is present, the date+DJI key wins over the bare DJI_ key (frame uniqueness)."""
    full = parse_frame_group("01-02-2003_DJI_0123.jpg")
    assert full == "01-02-2003_DJI_0123"
    # and it must differ from the dateless key for the same number, or two distinct
    # flights sharing DJI counter 0123 would wrongly merge.
    assert full != parse_frame_group("DJI_0123.jpg")


def test_parse_frame_group_case_insensitive_marker():
    """The IGNORECASE flag means a lowercase 'dji' token is still recognized."""
    assert parse_frame_group("frame_dji_0009.jpg") == "DJI_0009"


# --------------------------------------------------------------------- get_spec
def test_get_spec_valid_component_returns_expected_spec():
    """A known component name resolves to its ComponentSpec with the right classes/folder."""
    spec = get_spec("vari-grip")
    assert spec.name == "vari-grip"
    assert spec.folder == "vari-grip"
    assert spec.classes == ("good", "rust", "bird-nest")


def test_get_spec_unknown_component_raises_keyerror_with_message():
    """An unregistered component raises KeyError carrying the offending name."""
    with pytest.raises(KeyError) as exc:
        get_spec("not-a-real-component")
    # KeyError repr wraps the message in quotes; the message text itself is asserted.
    assert exc.value.args[0] == "Unknown component: not-a-real-component"


def test_get_spec_passthrough_returns_same_object_identity():
    """Passing a ComponentSpec through returns the very same object (no copy/lookup)."""
    custom = ComponentSpec(name="x", folder="x", classes=("a", "b"))
    assert get_spec(custom) is custom


def test_get_spec_passthrough_skips_registry_even_for_unknown_name():
    """The identity path bypasses the registry: a spec with an unknown name still passes."""
    rogue = ComponentSpec(name="ghost-component", folder="ghost", classes=("good",))
    assert get_spec(rogue) is rogue


# ----------------------------------------------------- ComponentSpec.canonical
def test_componentspec_canonical_maps_known_aliases():
    """label_map rewrites raw folder names to canonical classes ('corrosao'/'normal')."""
    spec = get_spec("polymer-insulator-upper-shackle")
    assert spec.canonical("corrosão") == "rust"
    assert spec.canonical("corrosao") == "rust"
    assert spec.canonical("normal") == "good"


def test_componentspec_canonical_passthrough_for_unmapped_label():
    """A label absent from label_map is returned unchanged (already-canonical case)."""
    spec = get_spec("polymer-insulator-upper-shackle")
    assert spec.canonical("rust") == "rust"
    assert spec.canonical("totally-unknown") == "totally-unknown"


def test_componentspec_canonical_identity_when_no_label_map():
    """A spec with an empty label_map is a pure identity over labels."""
    spec = get_spec("glass-insulator")  # no label_map declared
    assert spec.label_map == {}
    assert spec.canonical("missing-cap") == "missing-cap"


# ------------------------------------------------------------------ CropDataset
def _make_samples() -> list[Sample]:
    # Three crops: two from frame ...0001 (labels good, rust), one from ...0002 (rust).
    return [
        Sample(path=Path("a/15-03-2024_DJI_0001.jpg"), label=0, group="15-03-2024_DJI_0001"),
        Sample(path=Path("a/15-03-2024_DJI_0001_b.jpg"), label=1, group="15-03-2024_DJI_0001"),
        Sample(path=Path("a/16-03-2024_DJI_0002.jpg"), label=1, group="16-03-2024_DJI_0002"),
    ]


def test_cropdataset_len_matches_sample_count():
    """__len__ is just the number of backing samples."""
    ds = CropDataset(_make_samples(), classes=("good", "rust"))
    assert len(ds) == 3


def test_cropdataset_class_counts_maps_label_index_to_name():
    """class_counts() tallies samples per class NAME via classes[label] (1 good, 2 rust)."""
    ds = CropDataset(_make_samples(), classes=("good", "rust"))
    assert ds.class_counts() == {"good": 1, "rust": 2}


def test_cropdataset_class_counts_includes_zero_for_absent_class():
    """Every declared class appears, even with zero samples (here only 'rust' is present)."""
    only_rust = [Sample(path=Path("a/DJI_0005.jpg"), label=1, group="DJI_0005")]
    ds = CropDataset(only_rust, classes=("good", "rust"))
    # 'good' must still be a key with 0 — the splitter relies on the full class keyset.
    assert ds.class_counts() == {"good": 0, "rust": 1}


def test_cropdataset_class_counts_empty_dataset_all_zero():
    """An empty dataset yields a count of 0 for each declared class (no missing keys)."""
    ds = CropDataset([], classes=("good", "rust", "bird-nest"))
    assert ds.class_counts() == {"good": 0, "rust": 0, "bird-nest": 0}


def test_cropdataset_labels_preserves_order_and_values():
    """labels() returns the per-sample integer labels in sample order."""
    ds = CropDataset(_make_samples(), classes=("good", "rust"))
    assert ds.labels() == [0, 1, 1]


def test_cropdataset_groups_preserves_order_and_values():
    """groups() returns per-sample frame keys in order (the anti-leakage grouping vector)."""
    ds = CropDataset(_make_samples(), classes=("good", "rust"))
    assert ds.groups() == [
        "15-03-2024_DJI_0001",
        "15-03-2024_DJI_0001",
        "16-03-2024_DJI_0002",
    ]


def test_cropdataset_groups_and_labels_align_index_for_index():
    """labels() and groups() are index-aligned: same sample contributes to both vectors."""
    samples = _make_samples()
    ds = CropDataset(samples, classes=("good", "rust"))
    labels, groups = ds.labels(), ds.groups()
    assert len(labels) == len(groups) == len(samples)
    for i, s in enumerate(samples):
        assert labels[i] == s.label
        assert groups[i] == s.group


def test_cropdataset_classes_coerced_to_tuple():
    """The constructor stores classes as a tuple even if a list was passed in."""
    ds = CropDataset([], classes=["good", "rust"])  # list input
    assert ds.classes == ("good", "rust")
    assert isinstance(ds.classes, tuple)


def test_cropdataset_single_class_counts():
    """Boundary: a single-class dataset counts every sample under that one class."""
    samples = [
        Sample(path=Path(f"a/DJI_000{i}.jpg"), label=0, group=f"DJI_000{i}")
        for i in range(4)
    ]
    ds = CropDataset(samples, classes=("missing-cap",))
    assert ds.class_counts() == {"missing-cap": 4}
    assert ds.labels() == [0, 0, 0, 0]


# -------------------------------------------------------------- Sample dataclass
def test_sample_is_frozen():
    """Sample is a frozen dataclass — labels/groups can't be mutated after scan."""
    s = Sample(path=Path("a/DJI_0001.jpg"), label=0, group="DJI_0001")
    with pytest.raises(Exception):  # FrozenInstanceError (a subclass of Exception)
        s.label = 1  # type: ignore[misc]


# -------------------------------------------------------- module-level registry
def test_supervised_components_keys_match_spec_names():
    """Each registry key equals its spec's .name (lookups and specs stay in sync)."""
    for key, spec in datasets.SUPERVISED_COMPONENTS.items():
        assert key == spec.name


def test_supervised_components_classes_have_good_first():
    """Index 0 is 'good' for every component (the source comment: 'defect != good')."""
    for spec in datasets.SUPERVISED_COMPONENTS.values():
        assert spec.classes[0] == "good"
