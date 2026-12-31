"""Unit tests for core data quality, OOD gate, and anti-leakage guardrails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from ml.audit_data import _audit_yolo_label, audit_dataset
from ml.ood_check import validate_cxr_image
from ml.train import build_runtime_data_yaml


def _make_synthetic_cxr(path: Path, size: tuple[int, int] = (512, 512)) -> Path:
    """Create a synthetic grayscale textured image resembling X-ray statistics."""
    rng = np.random.default_rng(42)
    y = np.linspace(0, 1, size[1])[:, None]
    x = np.linspace(0, 1, size[0])[None, :]
    base = 120 + 60 * np.sin(np.pi * x) * np.sin(np.pi * y)
    noise = rng.normal(0, 18, size=(size[1], size[0]))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").convert("RGB").save(path)
    return path


def _make_colored_photo(path: Path, size: tuple[int, int] = (512, 512)) -> Path:
    """Create a strongly colored RGB image (simulating non-CXR upload like ambulance)."""
    rng = np.random.default_rng(7)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(rng.normal(200, 30, (size[1], size[0])), 0, 255)
    arr[:, :, 1] = np.clip(rng.normal(50, 20, (size[1], size[0])), 0, 255)
    arr[:, :, 2] = np.clip(rng.normal(40, 20, (size[1], size[0])), 0, 255)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_ood_accepts_grayscale_cxr_like_image(tmp_path: Path) -> None:
    p = _make_synthetic_cxr(tmp_path / "cxr.png")
    res = validate_cxr_image(p)
    assert res.is_valid, res.message


def test_ood_rejects_colored_non_cxr_image(tmp_path: Path) -> None:
    p = _make_colored_photo(tmp_path / "ambulance.jpg")
    res = validate_cxr_image(p)
    assert not res.is_valid
    assert any("colored" in r.lower() for r in res.reasons)


def test_ood_rejects_low_resolution_thumbnail(tmp_path: Path) -> None:
    p = _make_synthetic_cxr(tmp_path / "thumb.jpg", size=(180, 150))
    res = validate_cxr_image(p)
    assert not res.is_valid
    assert any("resolution" in r.lower() for r in res.reasons)


def test_audit_label_catches_bad_and_valid_lines(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.3\n5 0.5 0.5 0.2 0.2\n0 1.2 0.5 0.2 0.2\n", encoding="utf-8")
    res = _audit_yolo_label(lbl, valid_classes={0, 1})
    assert res["box_count"] == 1
    assert len(res["bad_lines"]) == 2


def test_audit_detects_cross_split_leakage(tmp_path: Path) -> None:
    for sp in ("train", "val"):
        (tmp_path / "images" / sp).mkdir(parents=True)
        (tmp_path / "labels" / sp).mkdir(parents=True)
    img_train = _make_synthetic_cxr(tmp_path / "images" / "train" / "a.png")
    (tmp_path / "images" / "val" / "b.png").write_bytes(img_train.read_bytes())
    (tmp_path / "labels" / "train" / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "labels" / "val" / "b.txt").write_text("", encoding="utf-8")

    report = audit_dataset(tmp_path, valid_classes={0, 1})
    assert report["dimensions"]["integrity_leakage"]["cross_split_exact_md5_leaks"] == 1


def test_train_guardrail_blocks_val_equals_train(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    bad_yaml = tmp_path / "bad_data.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"path": str(ds_dir), "train": "images/train", "val": "images/train", "nc": 1, "names": {0: "tb"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        build_runtime_data_yaml(bad_yaml, tmp_path / "out")
