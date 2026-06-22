"""Leakage-safe train/val splits, grouped by flight frame.

Two modes:
  - "official": uses the dataset's train/ and val/ folders, but OPTIONALLY removes from val
    the crops whose frame also appears in train (the base's official split has some
    frames that cross over — e.g.: glass has 11 frames in common). Comparable to the paper.
  - "clean": pools everything and redoes the split with GroupShuffleSplit by frame, ensuring that
    no frame crosses over. A more honest field estimate. (Recommended for "confidence".)
"""
from __future__ import annotations

from sklearn.model_selection import GroupShuffleSplit

from .datasets import Sample, get_spec, scan_split


def _drop_val_leakage(train: list[Sample], val: list[Sample]) -> tuple[list[Sample], list[Sample]]:
    train_groups = {s.group for s in train}
    clean_val = [s for s in val if s.group not in train_groups]
    return train, clean_val


def official_split(component: str, drop_leakage: bool = True) -> tuple[list[Sample], list[Sample]]:
    train = scan_split(component, "train")
    val = scan_split(component, "val")
    if drop_leakage:
        train, val = _drop_val_leakage(train, val)
    return train, val


def clean_split(component: str, val_frac: float = 0.15, seed: int = 42) -> tuple[list[Sample], list[Sample]]:
    """Pools official train+val and redoes the split by frame (no frame crosses over)."""
    pooled = scan_split(component, "train") + scan_split(component, "val")
    groups = [s.group for s in pooled]
    labels = [s.label for s in pooled]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(gss.split(pooled, labels, groups))
    train = [pooled[i] for i in tr_idx]
    val = [pooled[i] for i in va_idx]
    return train, val


def get_split(component: str, mode: str = "clean", **kw) -> tuple[list[Sample], list[Sample]]:
    if mode == "official":
        return official_split(component, drop_leakage=kw.get("drop_leakage", True))
    if mode == "clean":
        return clean_split(component, val_frac=kw.get("val_frac", 0.15), seed=kw.get("seed", 42))
    raise ValueError(f"unknown split mode: {mode}")


def summarize_split(component: str, train: list[Sample], val: list[Sample]) -> dict:
    spec = get_spec(component)

    def counts(samples):
        d = {c: 0 for c in spec.classes}
        for s in samples:
            d[spec.classes[s.label]] += 1
        return d

    g_tr, g_va = {s.group for s in train}, {s.group for s in val}
    overlap = sorted(g_tr & g_va)
    return {
        "component": component,
        "classes": list(spec.classes),
        "train": counts(train),
        "val": counts(val),
        "train_frames": len(g_tr),
        "val_frames": len(g_va),
        "overlapping_frames": overlap,
        "leakage": len(overlap) > 0,
    }
