"""Disk-facing behavior of src/common/datasets.py: the split scanner and the crop Dataset.

These tests never touch the real D:\\ data. They build a tiny supervised-style tree under
pytest's `tmp_path` with REAL (PIL-saved) jpg/png files and monkeypatch the module-level
`SUPERVISED_DIR` that `scan_split` reads. No mocks: real images, real files, real torchvision
transform. Assertions pin concrete output values (labels, group keys, tensor shapes/dtypes),
hand-derived from the inputs, and exercise every error branch in the module.
"""
from __future__ import annotations

import pytest
from PIL import Image

from src.common import datasets as D
from src.common.datasets import (
    ComponentSpec,
    CropDataset,
    Sample,
    get_spec,
    parse_frame_group,
    scan_split,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_jpg(path, color=(10, 20, 30), size=(8, 6)):
    """Write a real (tiny) RGB jpg at `path`, creating parents. size = (W, H)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")
    return path


def _make_split(root, component_folder, split, files_by_label):
    """Build <root>/<component_folder>/<split>/<label>/<file> for each entry.

    files_by_label: {label_folder: [filename, ...]}.  Returns the split dir.
    """
    split_dir = root / component_folder / split
    for label, names in files_by_label.items():
        for name in names:
            _write_jpg(split_dir / label / name)
    return split_dir


# --------------------------------------------------------------------------- #
# parse_frame_group  (pure, but it drives the anti-leakage group key)
# --------------------------------------------------------------------------- #
def test_parse_frame_group_uses_date_plus_dji():
    """A filename with a date + DJI number groups on BOTH (the DJI counter resets per flight)."""
    assert parse_frame_group("23-06-2026_DJI_0042_crop3.jpg") == "23-06-2026_DJI_0042"


def test_parse_frame_group_date_and_dji_tolerate_separators():
    """The date/DJI regex accepts a space or no separator and a hyphen inside DJI."""
    # space between date and DJI, hyphen inside DJI -> still the canonical underscore key
    assert parse_frame_group("01-02-2024 DJI-7.png") == "01-02-2024_DJI_7"


def test_parse_frame_group_falls_back_to_dji_only_when_no_date():
    """Without a date, two crops of the same DJI number still share a group key."""
    assert parse_frame_group("DJI_0123_a.jpg") == "DJI_0123"
    assert parse_frame_group("foo-DJI-0123-b.jpg") == "DJI_0123"


def test_parse_frame_group_falls_back_to_filename_when_nothing_matches():
    """No date and no DJI token -> the whole filename is its own (singleton) group."""
    assert parse_frame_group("random_crop.jpg") == "random_crop.jpg"


# --------------------------------------------------------------------------- #
# ComponentSpec / get_spec
# --------------------------------------------------------------------------- #
def test_componentspec_canonical_maps_known_and_passes_through_unknown():
    """canonical() rewrites folder labels via label_map; unmapped names pass through unchanged."""
    spec = ComponentSpec(
        name="x", folder="x", classes=("good", "rust"),
        label_map={"normal": "good", "corrosão": "rust"},
    )
    assert spec.canonical("normal") == "good"
    assert spec.canonical("corrosão") == "rust"
    assert spec.canonical("good") == "good"        # already canonical -> unchanged


def test_get_spec_passthrough_for_spec_instance():
    """Passing a ComponentSpec returns the very same object (identity, no copy/lookup)."""
    spec = ComponentSpec(name="x", folder="x", classes=("good",))
    assert get_spec(spec) is spec


def test_get_spec_looks_up_registered_component_by_name():
    """A known string key resolves to its registered spec with the expected canonical classes."""
    spec = get_spec("glass-insulator")
    assert spec.folder == "glass-insulator"
    assert spec.classes == ("good", "missing-cap")


def test_get_spec_unknown_component_raises_keyerror():
    """An unregistered component name is a hard error (no silent default)."""
    with pytest.raises(KeyError, match="Unknown component"):
        get_spec("not-a-real-component")


# --------------------------------------------------------------------------- #
# scan_split  (the disk scan)
# --------------------------------------------------------------------------- #
def test_scan_split_labels_paths_and_groups(tmp_path, monkeypatch):
    """Each image becomes a Sample whose label is the class index, path is the file, and
    group is the frame key. Folders are scanned in sorted order, so 'good' (idx 0) precedes
    'missing-cap' (idx 1) for the glass-insulator spec."""
    _make_split(
        tmp_path, "glass-insulator", "train",
        {
            "good": ["23-06-2026_DJI_0001_a.jpg", "23-06-2026_DJI_0001_b.jpg"],
            "missing-cap": ["23-06-2026_DJI_0002_a.jpg"],
        },
    )
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)

    samples = scan_split("glass-insulator", "train")

    assert all(isinstance(s, Sample) for s in samples)
    assert len(samples) == 3
    # label index follows spec.classes order: good=0, missing-cap=1
    by_name = {s.path.name: s for s in samples}
    assert by_name["23-06-2026_DJI_0001_a.jpg"].label == 0
    assert by_name["23-06-2026_DJI_0001_b.jpg"].label == 0
    assert by_name["23-06-2026_DJI_0002_a.jpg"].label == 1
    # the two 'good' crops are the same flight frame -> identical group key (anti-leakage)
    assert by_name["23-06-2026_DJI_0001_a.jpg"].group == "23-06-2026_DJI_0001"
    assert by_name["23-06-2026_DJI_0001_b.jpg"].group == "23-06-2026_DJI_0001"
    assert by_name["23-06-2026_DJI_0002_a.jpg"].group == "23-06-2026_DJI_0002"
    # path points at the real file we wrote
    assert by_name["23-06-2026_DJI_0001_a.jpg"].path.is_file()


def test_scan_split_applies_label_map_canonicalization(tmp_path, monkeypatch):
    """Inconsistent folder names are normalized via label_map before indexing:
    'normal' -> good (0) and 'corrosão' -> rust (1) for the upper-shackle spec."""
    _make_split(
        tmp_path, "polymer-insulator-upper-shackle", "val",
        {"normal": ["DJI_0005.jpg"], "corrosão": ["DJI_0006.jpg"]},
    )
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)

    samples = scan_split("polymer-insulator-upper-shackle", "val")

    by_name = {s.path.name: s.label for s in samples}
    assert by_name == {"DJI_0005.jpg": 0, "DJI_0006.jpg": 1}


def test_scan_split_only_picks_up_image_extensions(tmp_path, monkeypatch):
    """Non-image files in a label folder (e.g. a stray .txt) are ignored by the extension filter."""
    split_dir = _make_split(tmp_path, "glass-insulator", "train", {"good": ["DJI_0001.jpg"]})
    (split_dir / "good" / "notes.txt").write_text("ignore me")
    (split_dir / "good" / "thumb.PNG").parent.mkdir(parents=True, exist_ok=True)
    _write_jpg(split_dir / "good" / "extra.PNG")  # uppercase ext is matched (suffix.lower())
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)

    names = {s.path.name for s in scan_split("glass-insulator", "train")}
    assert names == {"DJI_0001.jpg", "extra.PNG"}


def test_scan_split_missing_split_dir_raises_filenotfound(tmp_path, monkeypatch):
    """Pointing at a component/split that does not exist on disk is a FileNotFoundError."""
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)  # empty tree
    with pytest.raises(FileNotFoundError, match="Split not found"):
        scan_split("glass-insulator", "train")


def test_scan_split_unmapped_label_folder_raises_valueerror(tmp_path, monkeypatch):
    """A label folder whose (canonical) name is not in spec.classes is a hard error,
    naming both the raw and canonical label."""
    _make_split(tmp_path, "glass-insulator", "train", {"bogus": ["DJI_0001.jpg"]})
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)
    with pytest.raises(ValueError, match=r"Label 'bogus' -> 'bogus' is not in classes"):
        scan_split("glass-insulator", "train")


def test_scan_split_empty_split_raises_valueerror(tmp_path, monkeypatch):
    """A split dir that exists but yields no images (only empty class folders) raises ValueError."""
    split_dir = tmp_path / "glass-insulator" / "train"
    (split_dir / "good").mkdir(parents=True)  # class dir exists but has no image
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)
    with pytest.raises(ValueError, match="No image found"):
        scan_split("glass-insulator", "train")


# --------------------------------------------------------------------------- #
# CropDataset  (the Dataset over scanned samples)
# --------------------------------------------------------------------------- #
def _two_real_samples(tmp_path):
    """Two real jpgs (8x6 px) -> [Sample(label0), Sample(label1)], classes=('good','rust')."""
    p0 = _write_jpg(tmp_path / "a.jpg", color=(255, 0, 0))
    p1 = _write_jpg(tmp_path / "b.jpg", color=(0, 255, 0))
    samples = [
        Sample(path=p0, label=0, group="g0"),
        Sample(path=p1, label=1, group="g1"),
    ]
    return samples, ("good", "rust")


def test_cropdataset_getitem_without_transform_returns_pil_rgb_and_label(tmp_path):
    """With no transform, __getitem__ returns the decoded PIL image (RGB, original 8x6 size)
    paired with the integer label of that sample."""
    samples, classes = _two_real_samples(tmp_path)
    ds = CropDataset(samples, classes)  # transform=None

    img, label = ds[1]
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (8, 6)           # PIL size is (W, H)
    assert label == 1                   # matches Sample(label=1)
    assert isinstance(label, int)


def test_cropdataset_getitem_applies_transform_to_tensor(tmp_path):
    """When a transform is supplied it IS applied: ToTensor yields a float CxHxW tensor in
    [0,1]; the red image's channel 0 is ~1.0 and channels 1,2 are ~0.0. Label is untouched."""
    import torch
    from torchvision import transforms

    samples, classes = _two_real_samples(tmp_path)
    ds = CropDataset(samples, classes, transform=transforms.ToTensor())

    img, label = ds[0]  # the pure-red 8x6 image
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == (3, 6, 8)       # ToTensor -> (C, H, W)
    assert img.min() >= 0.0 and img.max() <= 1.0
    # red fill (255,0,0): R channel saturated, G/B near zero (jpeg is lossy -> tolerances)
    assert img[0].mean().item() == pytest.approx(1.0, abs=0.05)
    assert img[1].mean().item() == pytest.approx(0.0, abs=0.05)
    assert img[2].mean().item() == pytest.approx(0.0, abs=0.05)
    assert label == 0


def test_cropdataset_len_labels_and_groups(tmp_path):
    """len(), labels() and groups() report exactly what was scanned, in sample order."""
    samples, classes = _two_real_samples(tmp_path)
    ds = CropDataset(samples, classes)
    assert len(ds) == 2
    assert ds.labels() == [0, 1]
    assert ds.groups() == ["g0", "g1"]


def test_cropdataset_class_counts_keys_all_classes_even_when_zero(tmp_path):
    """class_counts() is keyed by class NAME and includes classes with zero samples."""
    p0 = _write_jpg(tmp_path / "a.jpg")
    p1 = _write_jpg(tmp_path / "b.jpg")
    # both samples are 'good' (label 0); 'rust' must still appear with count 0
    samples = [Sample(path=p0, label=0, group="g0"), Sample(path=p1, label=0, group="g1")]
    ds = CropDataset(samples, ("good", "rust"))
    assert ds.class_counts() == {"good": 2, "rust": 0}


def test_cropdataset_classes_coerced_to_tuple(tmp_path):
    """A list of class names passed in is stored as an (immutable) tuple."""
    p0 = _write_jpg(tmp_path / "a.jpg")
    ds = CropDataset([Sample(path=p0, label=0, group="g0")], ["good", "rust"])
    assert ds.classes == ("good", "rust")
    assert isinstance(ds.classes, tuple)


def test_cropdataset_roundtrip_from_scan_split(tmp_path, monkeypatch):
    """End-to-end: scan_split feeds CropDataset, and __getitem__ decodes the on-disk crop
    with the label scan_split assigned (good=0)."""
    _make_split(tmp_path, "glass-insulator", "train", {"good": ["DJI_0001.jpg"]})
    monkeypatch.setattr(D, "SUPERVISED_DIR", tmp_path)
    samples = scan_split("glass-insulator", "train")
    spec = get_spec("glass-insulator")
    ds = CropDataset(samples, spec.classes)

    img, label = ds[0]
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert label == 0
