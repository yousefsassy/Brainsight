"""M6/M7 inference tests (CPU only): input validation, preprocessing parity, checkpoint loading,
output shapes. Synthetic checkpoints are randomly initialized and test wiring only."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from brainsight.data import LGGSliceDataset, PreprocessConfig, load_split
from brainsight.data.dataset import load_tiff_pair
from brainsight.data.index import data_dir, kagglehub_root
from brainsight.inference import (
    FLAIR,
    UnsupportedImageError,
    input_warnings,
    list_checkpoints,
    load_model,
    predict,
    preprocess,
    read_mri_tiff,
    validate_image,
)
from brainsight.models import build_model
from brainsight.training import TrainConfig


def fake_slice(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((256, 256, 3), np.uint8)
    image[40:220, 50:200] = rng.integers(1, 256, (180, 150, 3))  # head on a black background
    return image


def save_checkpoint(path, arch: str = "A5", variant: str = "main", **preprocess):
    torch.manual_seed(0)
    model = build_model(arch)
    torch.save(
        {
            "experiment": f"{arch.lower()}-test__{variant}__s42",
            "train_config": TrainConfig(arch=arch, variant=variant).to_dict(),
            "preprocess": asdict(PreprocessConfig(**preprocess)),
            "data": {"split_id": "lgg_patient_split_v1"},
            "model_config": model.config.to_dict(),
            "format": 1,
            "git": {"commit": "0" * 40, "dirty": False},
            "epoch": 3,
            "kind": "best",
            "state_dict": model.state_dict(),
            "metrics": {"patient_dice": 0.5},
        },
        path,
    )
    return model


@pytest.mark.parametrize("normalization", ["slice_zscore", "unit"])
def test_preprocess_matches_dataset(normalization):
    image = fake_slice()
    cfg = PreprocessConfig(normalization=normalization)
    arrays = {
        "images": image.transpose(2, 0, 1)[None],
        "masks": np.zeros((1, 256, 256), np.uint8),
        "patient_id": np.array(["p"]),
        "slice_index": np.array([1]),
        "subset": np.array(["validation"]),
    }
    expected = LGGSliceDataset(arrays, "validation", cfg)[0]["image"]
    got = preprocess(image, cfg)
    assert got.shape == (1, 3, 256, 256) and got.dtype == torch.float32
    assert torch.equal(got[0], expected)


def test_validate_image_rejects_non_mri():
    validate_image(fake_slice())
    with pytest.raises(UnsupportedImageError):
        validate_image(np.zeros((256, 256), np.uint8))  # grayscale array
    with pytest.raises(UnsupportedImageError):
        validate_image(fake_slice().astype(np.float32))
    with pytest.raises(UnsupportedImageError):
        validate_image(np.zeros((512, 512, 3), np.uint8))
    # FLAIR-only dataset slices have identical channels: accepted with a warning (D-026)
    gray = np.repeat(fake_slice()[..., FLAIR : FLAIR + 1], 3, axis=-1)
    assert validate_image(gray) is gray
    assert any("identical" in w for w in input_warnings(gray))


def test_input_warning_for_photo_like_image():
    assert input_warnings(fake_slice()) == []
    photo = np.random.default_rng(1).integers(1, 256, (256, 256, 3), dtype=np.uint8)
    assert input_warnings(photo)


def test_read_mri_tiff_formats(tmp_path):
    image = fake_slice()
    Image.fromarray(image).save(tmp_path / "s.tif")
    assert np.array_equal(read_mri_tiff(tmp_path / "s.tif"), image)
    Image.fromarray(image).save(tmp_path / "s.png")
    with pytest.raises(UnsupportedImageError, match="TIFF"):
        read_mri_tiff(tmp_path / "s.png")
    Image.fromarray(image[..., 1]).save(tmp_path / "g.tif")
    with pytest.raises(UnsupportedImageError, match="mode"):
        read_mri_tiff(tmp_path / "g.tif")


@pytest.mark.parametrize("arch", ["A1", "A2", "A5"])
def test_load_and_predict_shapes(tmp_path, arch):
    model = save_checkpoint(tmp_path / "best.pt", arch, normalization="unit")
    loaded = load_model(tmp_path / "best.pt")
    assert not loaded.model.training and loaded.preprocess.normalization == "unit"
    for a, b in zip(loaded.model.state_dict().values(), model.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    p = loaded.provenance
    assert (p["arch"], p["seed"], p["epoch"], p["development_checkpoint"]) == (arch, 42, 3, False)
    assert len(p["checkpoint_sha256"]) == 64 and "/" not in p["checkpoint_file"]

    pred = predict(loaded, fake_slice(), attention=True)
    assert pred.probability.shape == (256, 256) and pred.probability.dtype == np.float32
    assert ((pred.probability >= 0) & (pred.probability <= 1)).all()
    assert np.array_equal(pred.mask, pred.probability > 0.5) and pred.threshold == 0.5
    assert (pred.cls_probability is not None) == (arch == "A5")
    if arch == "A1":
        assert pred.attention is None
    else:
        assert [a.shape for a in pred.attention] == [(256, 256), (128, 128), (64, 64), (32, 32)]
    with torch.no_grad():
        raw = loaded.model(preprocess(fake_slice(), loaded.preprocess)).seg_logits
    assert np.allclose(pred.probability, torch.sigmoid(raw)[0, 0].numpy(), atol=1e-6)


def test_development_checkpoint_is_flagged(tmp_path):
    save_checkpoint(tmp_path / "best.pt", "A1", variant="smoke")
    pred = predict(load_model(tmp_path / "best.pt"), fake_slice())
    assert pred.provenance["development_checkpoint"]
    assert any("development checkpoint" in w for w in pred.warnings)


def test_load_rejects_foreign_checkpoint(tmp_path):
    torch.save(
        {"model_config": {"arch": "A1"}, "state_dict": build_model("A1").state_dict()},
        tmp_path / "x.pt",
    )
    with pytest.raises(ValueError, match="not a BrainSight"):
        load_model(tmp_path / "x.pt")


def test_list_checkpoints_skips_unfinished(tmp_path):
    import json

    for name, finished in (("done", True), ("running", False)):
        run = tmp_path / name
        run.mkdir()
        (run / "best.pt").write_bytes(b"")
        cfg = {"experiment": name, "train_config": TrainConfig(variant="main").to_dict()}
        (run / "config.json").write_text(json.dumps(cfg))
        if finished:
            summary = {"status": "completed", "best_epoch": 5, "best_patient_dice": 0.8}
            (run / "summary.json").write_text(json.dumps(summary))
    rows = list_checkpoints(tmp_path)
    assert [r["experiment"] for r in rows] == ["done"]
    assert rows[0]["validation_patient_dice"] == 0.8


def _validation_tiffs():
    root = kagglehub_root(data_dir())
    if not root.is_dir():
        return []
    patient = load_split()["patients"]["validation"][0]  # validation only, never test
    return sorted(root.glob(f"**/{patient}/{patient}_*[0-9].tif"))[:3]


@pytest.mark.skipif(not _validation_tiffs(), reason="LGG dataset not downloaded")
def test_reader_matches_m1_loader_on_real_tiffs():
    for path in _validation_tiffs():
        image, _ = load_tiff_pair(str(path), str(path.with_name(path.stem + "_mask.tif")))
        assert np.array_equal(read_mri_tiff(path), image)
        assert input_warnings(image) == []
