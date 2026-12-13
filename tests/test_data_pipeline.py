"""M1 data pipeline tests. Synthetic data, except the ``real`` tests which need the local cache."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from brainsight.data import PreprocessConfig, build_datasets, build_loaders, index
from brainsight.data.dataset import LGGSliceDataset, cache_path, load_tiff_pair
from brainsight.reproducibility import seed_everything

# ---------- synthetic helpers ----------


def write_pair(folder, pid, sl, image, mask):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(folder / f"{pid}_{sl}.tif")
    Image.fromarray(mask).save(folder / f"{pid}_{sl}_mask.tif")


def rand_pair(seed, fg=True):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), np.uint8)
    if fg:
        mask[100:140, 90:150] = 255
    return image, mask


def synthetic_arrays(n=12):
    rng = np.random.default_rng(0)
    masks = np.zeros((n, 256, 256), np.uint8)
    for i in range(0, n, 2):  # half the slices positive, one lesion near the border
        masks[i, 20 + i * 10 : 60 + i * 10, 30:90] = 1
    masks[2, 0:6, 0:6] = 1
    images = rng.integers(0, 256, (n, 3, 256, 256), dtype=np.uint8)
    return {
        "images": images,
        "masks": masks,
        "patient_id": np.array([f"P{i % 3}" for i in range(n)]),
        "slice_index": np.arange(n),
        "subset": np.array(["train", "validation", "test"] * (n // 3)),
    }


# ---------- pairing, dedup, fingerprint, split ----------


def test_pairing_and_dedup(tmp_path):
    for root in ("a/kaggle_3m", "b/kaggle_3m"):  # dataset stored twice, as in the archive
        for sl in (1, 2):
            write_pair(tmp_path / root / "TCGA_X_1_2000", "TCGA_X_1_2000", sl, *rand_pair(sl))
    pairs = index.discover_pairs(tmp_path)
    assert len(pairs) == 4
    assert all(p.endswith(".tif") and not p.endswith("_mask.tif") for p in pairs["image_path"])
    assert (pairs["mask_path"].str.replace("_mask.tif", ".tif") == pairs["image_path"]).all()
    unique, report = index.deduplicate(pairs)
    assert len(unique) == 2 and report["copies_removed"] == 2
    assert report["images_shared_across_patients"] == 0
    assert index.fingerprint(unique) == index.fingerprint(unique.iloc[::-1])


def test_pairing_rejects_orphan_image(tmp_path):
    folder = tmp_path / "TCGA_X_1_2000"
    write_pair(folder, "TCGA_X_1_2000", 1, *rand_pair(1))
    Image.fromarray(rand_pair(2)[0]).save(folder / "TCGA_X_1_2000_2.tif")
    with pytest.raises(ValueError, match="pairing"):
        index.discover_pairs(tmp_path)


def test_dedup_rejects_conflicting_copies(tmp_path):
    write_pair(tmp_path / "a" / "TCGA_X_1_2000", "TCGA_X_1_2000", 1, *rand_pair(1))
    write_pair(tmp_path / "b" / "TCGA_X_1_2000", "TCGA_X_1_2000", 1, *rand_pair(1, fg=False))
    with pytest.raises(ValueError, match="different content"):
        index.deduplicate(index.discover_pairs(tmp_path))


def test_dedup_flags_identical_image_across_patients(tmp_path):
    image, mask = rand_pair(1)
    write_pair(tmp_path / "TCGA_X_1_2000", "TCGA_X_1_2000", 1, image, mask)
    write_pair(tmp_path / "TCGA_Y_2_2000", "TCGA_Y_2_2000", 1, image, mask)
    _, report = index.deduplicate(index.discover_pairs(tmp_path))
    assert report["images_shared_across_patients"] == 1


def test_split_manifest_disjoint_and_complete():
    manifest = index.load_split()
    patients = [p for s in index.SUBSETS for p in manifest["patients"][s]]
    assert len(patients) == len(set(patients)) == 110
    assert [len(manifest["patients"][s]) for s in index.SUBSETS] == [77, 17, 16]


def test_tiff_validation(tmp_path):
    image, mask = rand_pair(1)
    write_pair(tmp_path, "P", 1, image, mask)
    got_image, got_mask = load_tiff_pair(tmp_path / "P_1.tif", tmp_path / "P_1_mask.tif")
    assert np.array_equal(got_image, image) and np.array_equal(got_mask, mask)
    Image.fromarray(np.full((256, 256), 7, np.uint8)).save(tmp_path / "bad_mask.tif")
    with pytest.raises(ValueError, match="mask"):
        load_tiff_pair(tmp_path / "P_1.tif", tmp_path / "bad_mask.tif")


# ---------- Dataset, transforms, loaders ----------


def test_sample_contract_and_eval_preprocessing_is_deterministic():
    arrays = synthetic_arrays()
    ds = build_datasets(PreprocessConfig(normalization="unit"), arrays=arrays)
    assert not ds["validation"].train and not ds["test"].train and ds["train"].train
    s = ds["validation"][0]
    assert s["image"].shape == (3, 256, 256) and s["image"].dtype == torch.float32
    assert s["mask"].shape == (1, 256, 256) and s["mask"].dtype == torch.float32
    assert s["label"].shape == (1,)
    assert isinstance(s["patient_id"], str) and isinstance(s["slice_index"], int)
    raw = arrays["images"][arrays["subset"] == "validation"][0]
    assert torch.equal(s["image"], torch.from_numpy(raw).float() / 255)
    assert torch.equal(ds["validation"][0]["image"], s["image"])  # repeatable


@pytest.mark.parametrize("normalization", ["unit", "slice_zscore"])
def test_augmented_masks_binary_and_labels_consistent(normalization):
    cfg = PreprocessConfig(
        normalization=normalization, rotate_deg=30, scale_range=0.3, intensity_jitter=0.1
    )
    ds = LGGSliceDataset(synthetic_arrays(), "train", cfg, train=True)
    torch.manual_seed(0)
    for _ in range(5):
        for i in range(len(ds)):
            s = ds[i]
            assert set(s["mask"].unique().tolist()) <= {0.0, 1.0}
            assert s["label"].item() == float(s["mask"].any())
            assert torch.isfinite(s["image"]).all()


def test_label_follows_transformed_mask():
    arrays = synthetic_arrays()
    arrays["masks"][:] = 0
    arrays["masks"][:, 0:4, 0:4] = 1  # corner lesion: zooming in pushes it out of the frame
    cfg = PreprocessConfig(hflip_p=0, rotate_deg=0, scale_range=0.9)
    ds = LGGSliceDataset(arrays, "train", cfg, train=True)
    torch.manual_seed(0)
    labels = [ds[0]["label"].item() for _ in range(50)]
    assert 0.0 in labels and 1.0 in labels  # both outcomes occur and each matched its mask above


def test_flip_is_exact_and_synchronized():
    arrays = synthetic_arrays()
    cfg = PreprocessConfig(normalization="unit", hflip_p=1.0, rotate_deg=0)
    s = LGGSliceDataset(arrays, "train", cfg, train=True)[0]
    i0 = np.flatnonzero(arrays["subset"] == "train")[0]
    expected = torch.from_numpy(arrays["images"][i0]).float().flip(-1) / 255
    assert torch.allclose(s["image"], expected, atol=1e-4)  # grid_sample float error
    assert torch.equal(s["mask"][0], torch.from_numpy(arrays["masks"][i0]).float().flip(-1))


def test_rotation_keeps_image_and_mask_aligned():
    arrays = synthetic_arrays()
    arrays["images"][:] = (arrays["masks"] * 255)[:, None]  # image is a picture of its mask
    cfg = PreprocessConfig(normalization="unit", hflip_p=0.5, rotate_deg=30, scale_range=0.2)
    ds = LGGSliceDataset(arrays, "train", cfg, train=True)
    torch.manual_seed(1)
    for _ in range(10):
        s = ds[0]
        img, msk = s["image"][1] > 0.5, s["mask"][0] > 0
        iou = (img & msk).sum() / (img | msk).sum()
        assert iou > 0.95


def test_loader_reproducible_and_batches():
    def first_batch():
        seed_everything(7)
        loaders = build_loaders(build_datasets(arrays=synthetic_arrays()), batch_size=4, seed=7)
        return next(iter(loaders["train"]))

    a, b = first_batch(), first_batch()
    assert a["image"].shape == (4, 3, 256, 256) and a["mask"].shape == (4, 1, 256, 256)
    assert a["label"].shape == (4, 1) and len(a["patient_id"]) == 4
    assert (
        torch.equal(a["image"], b["image"])
        and a["slice_index"].tolist() == b["slice_index"].tolist()
    )


def test_loader_workers_reproducible():
    def first_batch():
        ds = build_datasets(arrays=synthetic_arrays())
        return next(iter(build_loaders(ds, batch_size=4, num_workers=2, seed=3)["train"]))

    a, b = first_batch(), first_batch()
    assert torch.equal(a["image"], b["image"]) and torch.equal(a["mask"], b["mask"])


# ---------- real data (skipped without the local cache) ----------

real = pytest.mark.skipif(not cache_path().exists(), reason="dataset cache not built")


@real
def test_real_split_integrity():
    from brainsight.data import load_cache

    arrays = load_cache()
    manifest = index.load_split()
    for s in index.SUBSETS:
        assert set(arrays["patient_id"][arrays["subset"] == s]) == set(manifest["patients"][s])
    counts = [int((arrays["subset"] == s).sum()) for s in index.SUBSETS]
    assert counts == [2714, 643, 572]
    # no identical image content in two different subsets
    owner = {}
    for img, sub in zip(arrays["images"], arrays["subset"], strict=True):
        if img.max() == 0:
            continue  # blank slices carry no patient information
        assert owner.setdefault(img.tobytes(), sub) == sub
    assert set(np.unique(arrays["masks"]).tolist()) == {0, 1}


@real
def test_real_samples_match_contract():
    for norm in ("unit", "slice_zscore"):
        for name, d in build_datasets(PreprocessConfig(normalization=norm)).items():
            s = d[0]
            assert s["image"].shape == (3, 256, 256) and s["label"].item() == float(s["mask"].any())
            assert torch.isfinite(s["image"]).all(), name
            if norm == "unit":
                assert s["image"].min() >= 0 and s["image"].max() <= 1, name
