"""Leakage-safe split logic in src/common/splits.py, exercised on synthetic Samples.

We never touch D:\ / SUPERVISED_DIR. Instead we monkeypatch `splits.scan_split` to return
hand-built `Sample` lists keyed by frame `group`. This is *input injection*, not a behavior
mock: the real `_drop_val_leakage` / `GroupShuffleSplit` / `get_split` code runs unchanged, and
we assert on the concrete groups/labels/sizes it produces.

The one invariant that must never regress: no flight frame (`group`) may appear in BOTH train
and val — same-frame crops are near-duplicates and would leak val into train.
"""
from __future__ import annotations

import pytest

from src.common import splits
from src.common.datasets import Sample


def _mk(group: str, label: int, n: int = 1) -> list[Sample]:
    """n Samples sharing one frame `group` and `label`; paths are unique & deterministic."""
    return [Sample(path=f"{group}_{label}_{i}.jpg", label=label, group=group) for i in range(n)]


def _patch_scan(monkeypatch, train: list[Sample], val: list[Sample]) -> None:
    """Inject deterministic train/val Sample lists for whatever component name is asked."""
    def fake_scan(component, split):  # noqa: ANN001 - signature mirrors scan_split
        if split == "train":
            return list(train)
        if split == "val":
            return list(val)
        raise AssertionError(f"unexpected split {split!r}")

    monkeypatch.setattr(splits, "scan_split", fake_scan)


def _groups(samples: list[Sample]) -> set[str]:
    return {s.group for s in samples}


# --------------------------------------------------------------------------- official_split

def test_official_split_drops_val_crops_whose_frame_is_in_train(monkeypatch):
    """drop_leakage=True must remove from val exactly the samples whose group is also in train."""
    # frameA & frameB are train-only; frameX is shared (leaks); frameC is val-only.
    train = _mk("frameA", 0) + _mk("frameB", 1) + _mk("frameX", 0, n=2)
    val = _mk("frameX", 0, n=3) + _mk("frameC", 1, n=2)
    _patch_scan(monkeypatch, train, val)

    tr, va = splits.official_split("glass-insulator", drop_leakage=True)

    # train is returned untouched (same 4 samples).
    assert len(tr) == 4
    assert _groups(tr) == {"frameA", "frameB", "frameX"}
    # frameX is purged from val; only the 2 frameC crops survive.
    assert len(va) == 2
    assert _groups(va) == {"frameC"}
    # The leakage-free guarantee:
    assert _groups(tr).isdisjoint(_groups(va))


def test_official_split_keeps_leakage_when_drop_disabled(monkeypatch):
    """drop_leakage=False returns the raw official folders verbatim, shared frame and all."""
    train = _mk("frameA", 0) + _mk("frameX", 0, n=2)
    val = _mk("frameX", 0, n=3) + _mk("frameC", 1)
    _patch_scan(monkeypatch, train, val)

    tr, va = splits.official_split("glass-insulator", drop_leakage=False)

    assert len(tr) == 3 and len(va) == 4  # nothing dropped
    # The shared frame is STILL present on both sides (this is the un-cleaned baseline).
    assert "frameX" in _groups(tr) and "frameX" in _groups(va)


def test_official_split_default_drop_leakage_is_true(monkeypatch):
    """The default (no kwarg) must clean leakage — the comparable-but-honest default."""
    train = _mk("shared", 0)
    val = _mk("shared", 0, n=2) + _mk("valonly", 1)
    _patch_scan(monkeypatch, train, val)

    _, va = splits.official_split("glass-insulator")  # rely on default drop_leakage=True

    assert _groups(va) == {"valonly"}


# --------------------------------------------------------------------------- clean_split

def _clean_pool(monkeypatch):
    """A pool with enough distinct frames that a 0.5 split puts >=1 frame on each side."""
    # 6 frames, 2 crops each => 12 samples. Labels alternate so both sides can see both classes.
    train = _mk("f1", 0, 2) + _mk("f2", 1, 2) + _mk("f3", 0, 2)
    val = _mk("f4", 1, 2) + _mk("f5", 0, 2) + _mk("f6", 1, 2)
    _patch_scan(monkeypatch, train, val)
    return train + val


def test_clean_split_never_leaks_a_frame_across_train_val(monkeypatch):
    """GroupShuffleSplit by frame guarantees train/val groups are disjoint."""
    _clean_pool(monkeypatch)
    tr, va = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)

    assert _groups(tr).isdisjoint(_groups(va)), "a frame crossed train/val — leakage!"
    # Every input sample lands in exactly one side; none invented or lost.
    assert len(tr) + len(va) == 12
    # All 6 frames are accounted for, none duplicated across the split.
    assert _groups(tr) | _groups(va) == {"f1", "f2", "f3", "f4", "f5", "f6"}


def test_clean_split_is_reproducible_for_a_fixed_seed(monkeypatch):
    """Same seed -> identical partition (the production determinism requirement)."""
    _clean_pool(monkeypatch)
    tr1, va1 = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)
    tr2, va2 = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)

    assert [s.path for s in tr1] == [s.path for s in tr2]
    assert [s.path for s in va1] == [s.path for s in va2]


def test_clean_split_seed_changes_the_partition(monkeypatch):
    """A different seed must be able to produce a different frame->side assignment.

    With 6 frames and test_size=0.5, GroupShuffleSplit picks 3 frames for val; different seeds
    select different frame subsets, so the val group-set is not invariant to the seed.
    """
    _clean_pool(monkeypatch)
    _, va_a = splits.clean_split("glass-insulator", val_frac=0.5, seed=1)
    _, va_b = splits.clean_split("glass-insulator", val_frac=0.5, seed=7)

    # At least one of several seeds must differ; assert these two specific seeds disagree.
    assert _groups(va_a) != _groups(va_b)


def test_clean_split_val_frac_controls_val_frame_count(monkeypatch):
    """test_size is a fraction of *groups*: 6 frames * 0.5 = 3 val frames (hand-derived)."""
    _clean_pool(monkeypatch)
    _, va = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)
    assert len(_groups(va)) == 3  # round(6 * 0.5)

    _, va_small = splits.clean_split("glass-insulator", val_frac=1 / 6, seed=42)
    assert len(_groups(va_small)) == 1  # round(6 * 1/6)


def test_clean_split_keeps_multi_crop_frames_intact(monkeypatch):
    """A frame's crops move as a unit: a 2-crop frame contributes 0 or 2 samples to a side."""
    _clean_pool(monkeypatch)
    tr, va = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)

    for side in (tr, va):
        per_frame = {}
        for s in side:
            per_frame.setdefault(s.group, 0)
            per_frame[s.group] += 1
        # Each frame in this pool has exactly 2 crops; it must arrive whole.
        assert all(c == 2 for c in per_frame.values()), per_frame


# --------------------------------------------------------------------------- get_split dispatch

def test_get_split_dispatches_to_official(monkeypatch):
    """mode='official' routes to official_split and forwards drop_leakage."""
    train = _mk("shared", 0)
    val = _mk("shared", 0, n=2) + _mk("valonly", 1)
    _patch_scan(monkeypatch, train, val)

    tr_clean, va_clean = splits.get_split("glass-insulator", mode="official", drop_leakage=True)
    assert _groups(va_clean) == {"valonly"}  # leakage dropped

    tr_raw, va_raw = splits.get_split("glass-insulator", mode="official", drop_leakage=False)
    assert "shared" in _groups(va_raw)  # leakage kept -> proves the kwarg was forwarded


def test_get_split_dispatches_to_clean_and_forwards_seed(monkeypatch):
    """mode='clean' routes to clean_split, forwarding val_frac & seed (reproducibly)."""
    _clean_pool(monkeypatch)
    tr_g, va_g = splits.get_split("glass-insulator", mode="clean", val_frac=0.5, seed=42)
    tr_d, va_d = splits.clean_split("glass-insulator", val_frac=0.5, seed=42)

    # Same args -> get_split must reproduce clean_split exactly.
    assert [s.path for s in va_g] == [s.path for s in va_d]
    assert [s.path for s in tr_g] == [s.path for s in tr_d]
    assert _groups(tr_g).isdisjoint(_groups(va_g))


def test_get_split_default_mode_is_clean(monkeypatch):
    """No mode kwarg defaults to 'clean' (val_frac=0.15, seed=42)."""
    _clean_pool(monkeypatch)
    tr, va = splits.get_split("glass-insulator")
    tr_ref, va_ref = splits.clean_split("glass-insulator", val_frac=0.15, seed=42)
    assert [s.path for s in va] == [s.path for s in va_ref]
    assert [s.path for s in tr] == [s.path for s in tr_ref]


def test_get_split_unknown_mode_raises(monkeypatch):
    """An unrecognized mode is a hard error, not a silent fallback."""
    _patch_scan(monkeypatch, _mk("f1", 0), _mk("f2", 1))
    with pytest.raises(ValueError, match="unknown split mode: bogus"):
        splits.get_split("glass-insulator", mode="bogus")


# --------------------------------------------------------------------------- summarize_split

def test_summarize_split_counts_classes_and_flags_no_leakage(monkeypatch):
    """summarize_split maps integer labels back to class names and reports zero leakage."""
    # glass-insulator classes == ("good", "missing-cap"); label 0=good, 1=missing-cap.
    train = _mk("f1", 0, 2) + _mk("f2", 1)        # good:2, missing-cap:1
    val = _mk("f3", 1, 1) + _mk("f4", 0, 1)       # good:1, missing-cap:1

    summary = splits.summarize_split("glass-insulator", train, val)

    assert summary["component"] == "glass-insulator"
    assert summary["classes"] == ["good", "missing-cap"]
    assert summary["train"] == {"good": 2, "missing-cap": 1}
    assert summary["val"] == {"good": 1, "missing-cap": 1}
    assert summary["train_frames"] == 2
    assert summary["val_frames"] == 2
    assert summary["overlapping_frames"] == []
    assert summary["leakage"] is False


def test_summarize_split_detects_overlapping_frames(monkeypatch):
    """When a frame is on both sides, summarize reports it sorted and sets leakage=True."""
    train = _mk("zebra", 0) + _mk("alpha", 1)
    val = _mk("zebra", 0) + _mk("alpha", 1) + _mk("valonly", 0)

    summary = splits.summarize_split("glass-insulator", train, val)

    # Overlap is sorted for stable reporting.
    assert summary["overlapping_frames"] == ["alpha", "zebra"]
    assert summary["leakage"] is True
