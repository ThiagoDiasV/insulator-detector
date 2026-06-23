"""Unit tests for src/common/splits.py — leakage-safe split helpers.

Covered here (no disk needed):
  - _drop_val_leakage: removes val crops whose frame is also in train; leaves train intact.
  - summarize_split: class counts, distinct-frame counts, overlapping frames, leakage flag.
  - get_split: dispatch — only the unknown-mode error path is reachable without SUPERVISED_DIR.

NOT covered (require SUPERVISED_DIR on disk via scan_split): official_split, clean_split,
and the "official"/"clean" branches of get_split. Those read the real dataset folders; testing
them would need the supervised data tree, which is out of scope for a pure unit test.

Expected values are hand-computed from the inputs below, not read back from the functions.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import src.common.splits as splits
from src.common.datasets import Sample


def mk(name: str, label: int, group: str) -> Sample:
    """Build a Sample with a throwaway path; only label+group matter for these helpers."""
    return Sample(path=Path(f"/fake/{name}.jpg"), label=label, group=group)


# --------------------------------------------------------------- _drop_val_leakage
def test_drop_val_leakage_removes_val_samples_sharing_a_train_group():
    """Val crops whose frame (group) also appears in train are dropped from val."""
    train = [mk("t0", 0, "fA"), mk("t1", 1, "fB")]
    # v0 leaks (group fA is in train), v1 leaks (fB), v2 is clean (fZ)
    val = [mk("v0", 0, "fA"), mk("v1", 1, "fB"), mk("v2", 0, "fZ")]

    out_train, out_val = splits._drop_val_leakage(train, val)

    assert [s.group for s in out_val] == ["fZ"]
    assert len(out_val) == 1


def test_drop_val_leakage_leaves_train_unchanged_identity():
    """Train list is returned as-is (same object), never filtered."""
    train = [mk("t0", 0, "fA"), mk("t1", 0, "fA")]
    val = [mk("v0", 0, "fA")]

    out_train, out_val = splits._drop_val_leakage(train, val)

    assert out_train is train
    assert out_train == [train[0], train[1]]


def test_drop_val_leakage_no_overlap_keeps_all_val():
    """Disjoint groups -> val passes through untouched (every element retained, in order)."""
    train = [mk("t0", 0, "fA"), mk("t1", 1, "fB")]
    val = [mk("v0", 0, "fC"), mk("v1", 1, "fD")]

    _, out_val = splits._drop_val_leakage(train, val)

    assert out_val == val
    assert [s.group for s in out_val] == ["fC", "fD"]


def test_drop_val_leakage_drops_all_when_every_val_group_in_train():
    """If every val frame is also a train frame, val becomes empty."""
    train = [mk("t0", 0, "fA"), mk("t1", 0, "fB")]
    val = [mk("v0", 1, "fA"), mk("v1", 1, "fB")]

    _, out_val = splits._drop_val_leakage(train, val)

    assert out_val == []


def test_drop_val_leakage_empty_val_returns_empty():
    """Empty val in -> empty val out; train still passes through."""
    train = [mk("t0", 0, "fA")]
    out_train, out_val = splits._drop_val_leakage(train, [])

    assert out_val == []
    assert out_train is train


def test_drop_val_leakage_empty_train_keeps_all_val():
    """No train groups -> nothing can leak -> all val kept."""
    val = [mk("v0", 0, "fX"), mk("v1", 1, "fY")]
    out_train, out_val = splits._drop_val_leakage([], val)

    assert out_train == []
    assert out_val == val


def test_drop_val_leakage_keeps_multiple_val_crops_of_a_clean_frame():
    """Two val crops sharing one CLEAN frame are both kept (filter is per-sample by group)."""
    train = [mk("t0", 0, "fA")]
    val = [mk("v0", 0, "fB"), mk("v1", 1, "fB")]  # both fB, fB not in train

    _, out_val = splits._drop_val_leakage(train, val)

    assert len(out_val) == 2
    assert {s.group for s in out_val} == {"fB"}


# ------------------------------------------------------------------ summarize_split
def test_summarize_split_counts_classes_and_frames_three_class():
    """Per-class counts, distinct-frame counts, overlap and leakage for a 3-class component.

    vari-grip classes = ('good','rust','bird-nest') -> labels 0,1,2.
    train: good x2 (frames fA,fA,fB) ; rust x1 (fB) ; bird-nest x1 (fC)
      -> good=2, rust=1, bird-nest=1 ; distinct train frames = {fA,fB,fC} = 3
    val: good x1 (fB -> overlaps train) ; bird-nest x1 (fD)
      -> good=1, rust=0, bird-nest=1 ; distinct val frames = {fB,fD} = 2
    overlap of frame sets = {fB} -> leakage True.
    """
    train = [
        mk("t0", 0, "fA"), mk("t1", 0, "fA"),
        mk("t2", 1, "fB"), mk("t3", 0, "fB"),
        mk("t4", 2, "fC"),
    ]
    val = [mk("v0", 0, "fB"), mk("v1", 2, "fD")]

    out = splits.summarize_split("vari-grip", train, val)

    assert out["component"] == "vari-grip"
    assert out["classes"] == ["good", "rust", "bird-nest"]
    assert out["train"] == {"good": 3, "rust": 1, "bird-nest": 1}
    assert out["val"] == {"good": 1, "rust": 0, "bird-nest": 1}
    assert out["train_frames"] == 3
    assert out["val_frames"] == 2
    assert out["overlapping_frames"] == ["fB"]
    assert out["leakage"] is True


def test_summarize_split_no_leakage_flag_false():
    """Disjoint frame sets -> overlapping_frames empty and leakage False."""
    train = [mk("t0", 0, "fA"), mk("t1", 1, "fB")]
    val = [mk("v0", 0, "fC"), mk("v1", 1, "fD")]

    out = splits.summarize_split("glass-insulator", train, val)

    assert out["overlapping_frames"] == []
    assert out["leakage"] is False
    assert out["train_frames"] == 2
    assert out["val_frames"] == 2


def test_summarize_split_overlap_sorted_and_deduplicated():
    """overlapping_frames is the sorted set-intersection of the two frame sets.

    train frames {fB, fA, fC}; val frames {fC, fA, fA} -> intersection {fA, fC},
    returned sorted -> ['fA','fC'] (no duplicate fA even though it appears twice in val).
    """
    train = [mk("t0", 0, "fB"), mk("t1", 0, "fA"), mk("t2", 1, "fC")]
    val = [mk("v0", 0, "fC"), mk("v1", 1, "fA"), mk("v2", 0, "fA")]

    out = splits.summarize_split("glass-insulator", train, val)

    assert out["overlapping_frames"] == ["fA", "fC"]
    assert out["leakage"] is True
    # two val crops share fA, so val_frames counts distinct frames = {fA,fC} = 2
    assert out["val_frames"] == 2


def test_summarize_split_empty_val_zeros_all_classes():
    """Empty val -> every class count zero, zero frames, no overlap, no leakage."""
    train = [mk("t0", 0, "fA"), mk("t1", 1, "fA")]

    out = splits.summarize_split("glass-insulator", train, [])

    assert out["val"] == {"good": 0, "missing-cap": 0}
    assert out["val_frames"] == 0
    assert out["train_frames"] == 1  # both train crops share frame fA
    assert out["overlapping_frames"] == []
    assert out["leakage"] is False


def test_summarize_split_single_class_present_other_class_zero():
    """A class with no samples still appears in the count dict with value 0."""
    train = [mk("t0", 0, "fA"), mk("t1", 0, "fB")]  # only 'good' (label 0)
    val = [mk("v0", 0, "fC")]

    out = splits.summarize_split("glass-insulator", train, val)

    assert out["train"] == {"good": 2, "missing-cap": 0}
    assert out["val"] == {"good": 1, "missing-cap": 0}


def test_summarize_split_label_map_component_uses_canonical_class_names():
    """Counts key off canonical class names from spec.classes, not raw folder labels.

    polymer-insulator-upper-shackle has classes ('good','rust') with a label_map;
    summarize keys by spec.classes[label], so the dict keys are the canonical names.
    """
    train = [mk("t0", 0, "fA"), mk("t1", 1, "fB")]
    val = [mk("v0", 1, "fC")]

    out = splits.summarize_split("polymer-insulator-upper-shackle", train, val)

    assert set(out["train"].keys()) == {"good", "rust"}
    assert out["train"] == {"good": 1, "rust": 1}
    assert out["val"] == {"good": 0, "rust": 1}


def test_summarize_split_unknown_component_raises_keyerror():
    """An unknown component name surfaces get_spec's KeyError (no silent default)."""
    with pytest.raises(KeyError):
        splits.summarize_split("not-a-component", [], [])


# -------------------------------------------------------------------------- get_split
def test_get_split_unknown_mode_raises_valueerror():
    """get_split rejects any mode other than 'official'/'clean' with a ValueError."""
    with pytest.raises(ValueError, match="unknown split mode"):
        splits.get_split("glass-insulator", mode="bogus")


def test_get_split_unknown_mode_message_includes_mode():
    """The ValueError message echoes the bad mode string to aid debugging."""
    with pytest.raises(ValueError) as exc:
        splits.get_split("glass-insulator", mode="sideways")
    assert "sideways" in str(exc.value)
