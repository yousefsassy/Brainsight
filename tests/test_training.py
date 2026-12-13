"""M4 training tests: losses, metrics, early stopping, configs, train loop, checkpoints, resume.

The train-loop tests use tiny synthetic arrays on the CPU (fp32) so they are deterministic and fast.
"""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from brainsight.data import index
from brainsight.models import build_model
from brainsight.reproducibility import seed_everything
from brainsight.training import (
    EarlyStopping,
    NonFiniteLossError,
    TrainConfig,
    classification_metrics,
    confusion_counts,
    engine,
    evaluate,
    load_checkpoint,
    read_metrics,
    segmentation_metrics,
    soft_dice_loss,
    train,
    training_loss,
)
from brainsight.training.metrics import auroc

FAST = {"batch_size": 2, "num_workers": 0, "precision": "fp32", "max_epochs": 2}


def quiet(_message):
    pass


# --- losses -------------------------------------------------------------------------------------


def test_dice_loss_perfect_prediction_and_empty_masks():
    target = torch.zeros(2, 1, 16, 16)
    target[0, 0, 4:9, 4:9] = 1
    correct = (target * 2 - 1) * 50
    empty = torch.zeros(2, 1, 16, 16)
    for mode in ("batch", "slice"):
        assert soft_dice_loss(correct, target, mode) < 1e-3
        # smoothing defines 0/0 as Dice 1: an all-empty batch predicted empty costs nothing
        assert soft_dice_loss(torch.full_like(empty, -50), empty, mode) < 1e-6
        assert soft_dice_loss(torch.full_like(empty, 50), empty, mode) > 0.99
    with pytest.raises(ValueError):
        soft_dice_loss(correct, target, "pixel")


def test_dice_modes_differ_on_false_positive_in_empty_slice():
    target = torch.zeros(2, 1, 16, 16)
    target[0, 0, :8, :8] = 1
    logits = torch.where(target > 0, 50.0, -50.0)
    logits[1, 0, 0, 0] = 50.0  # one false-positive pixel on the empty slice
    per_slice = soft_dice_loss(logits, target, "slice")  # empty slice: 1 - 1/(1 + 1) = 0.5
    pooled = soft_dice_loss(logits, target, "batch")  # 1 - 129/130
    assert per_slice == pytest.approx(0.25, abs=1e-3)
    assert pooled == pytest.approx(1 - 129 / 130, abs=1e-4)


def test_loss_is_finite_for_extreme_logits_and_gradients_flow():
    target = torch.zeros(2, 1, 8, 8)
    target[0, 0, 2:4, 2:4] = 1
    logits = torch.full((2, 1, 8, 8), -1e4)
    logits[0] = 1e4
    logits.requires_grad_(True)
    for mode in ("batch", "slice"):
        loss, _ = training_loss(logits, target, dice_mode=mode)
        (grad,) = torch.autograd.grad(loss, logits)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
    soft = torch.randn(2, 1, 8, 8, requires_grad=True)
    loss, _ = training_loss(soft, target)
    loss.backward()
    assert soft.grad.abs().sum() > 0


def test_bce_takes_logits_and_seg_loss_is_weighted_sum():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8).to(torch.bfloat16)  # as under autocast
    target = (torch.rand(2, 1, 8, 8) > 0.7).float()
    loss, parts = training_loss(logits, target)
    expected_bce = F.binary_cross_entropy(torch.sigmoid(logits.float()), target)
    assert loss.dtype == torch.float32
    assert parts["bce"] == pytest.approx(expected_bce.item(), abs=1e-5)
    assert loss == pytest.approx((0.5 * parts["bce"] + 0.5 * parts["dice"]).item(), abs=1e-6)


def test_a5_loss_adds_weighted_classification_without_touching_segmentation():
    torch.manual_seed(0)
    logits, target = torch.randn(4, 1, 8, 8), (torch.rand(4, 1, 8, 8) > 0.8).float()
    cls_logits, label = torch.randn(4, 1), torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    seg_only, _ = training_loss(logits, target)
    total, parts = training_loss(logits, target, cls_logits, label, cls_weight=0.3)
    cls = F.binary_cross_entropy_with_logits(cls_logits, label)
    assert parts["seg"] == pytest.approx(seg_only.item())
    assert total == pytest.approx((seg_only + 0.3 * cls).item(), abs=1e-6)


# --- metrics ------------------------------------------------------------------------------------


def test_patient_macro_dice_pools_counts_per_patient():
    # [tp, fp, fn, tn] per slice. Patient a: slice Dice 1 and 0 (mean 0.5), pooled 20/110.
    counts = np.array([[10, 0, 0, 90], [0, 0, 90, 10], [0, 0, 0, 100]])
    m = segmentation_metrics(counts, ["a", "a", "b"])
    assert m["per_patient_dice"] == pytest.approx({"a": 20 / 110, "b": 1.0})
    assert m["patient_dice"] == pytest.approx((20 / 110 + 1.0) / 2)
    assert m["global_dice"] == pytest.approx(20 / 110)
    assert m["positive_slice_dice"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(10 / 100) and m["precision"] == 1.0
    assert m["empty_slice_fp_rate"] == 0.0
    assert m["iou"] == pytest.approx(10 / 100)
    assert m["specificity"] == 1.0


def test_metric_empty_conventions():
    fp_on_empty = segmentation_metrics(np.array([[0, 5, 0, 95]]), ["a"])
    assert fp_on_empty["global_dice"] == 0 and fp_on_empty["precision"] == 0
    assert fp_on_empty["recall"] == 1 and fp_on_empty["empty_slice_fp_rate"] == 1
    both_empty = segmentation_metrics(np.array([[0, 0, 0, 100]]), ["a"])
    assert both_empty["patient_dice"] == both_empty["precision"] == both_empty["recall"] == 1
    missed = segmentation_metrics(np.array([[0, 0, 7, 93]]), ["a"])
    assert missed["patient_dice"] == missed["precision"] == missed["recall"] == 0


def test_confusion_counts_threshold_is_strict():
    logits = torch.tensor([-3.0, 0.0, 0.1, 3.0]).reshape(1, 1, 2, 2)  # sigmoid(0) = 0.5: negative
    mask = torch.tensor([0.0, 1.0, 0.0, 1.0]).reshape(1, 1, 2, 2)
    assert confusion_counts(logits, mask).tolist() == [[1, 1, 1, 1]]


def test_classification_metrics_and_auroc():
    probs, labels = np.array([0.9, 0.8, 0.3, 0.1, 0.8]), np.array([1, 0, 1, 0, 1])
    pairs = [(p, n) for p in probs[labels == 1] for n in probs[labels == 0]]
    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs])
    assert auroc(probs, labels) == pytest.approx(brute)
    m = classification_metrics(probs, labels)
    assert m["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert m["accuracy"] == pytest.approx(0.6) and m["f1"] == pytest.approx(2 / 3)
    assert np.isnan(auroc(probs, np.ones(5)))


# --- selection and config -----------------------------------------------------------------------


def test_early_stopping_keeps_earlier_tie_ignores_nan_and_stops():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(1, 0.5)
    assert not stopper.step(2, 0.5)  # tie: the earlier epoch stays best
    assert stopper.best_epoch == 1 and not stopper.should_stop
    assert not stopper.step(3, float("nan"))
    assert stopper.should_stop
    assert stopper.step(4, 0.6) and stopper.bad_epochs == 0


def test_train_config_roundtrip_validation_and_toml(tmp_path):
    cfg = TrainConfig(arch="hybrid_unet", seed=43)
    assert cfg.arch == "A4" and cfg.experiment_name == "a4-hybrid_unet__main__s43"
    assert TrainConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    path = tmp_path / "c.toml"
    path.write_text('dice_mode = "slice"\nlr = 2e-4\n')
    loaded = TrainConfig.load(path, arch="A2", seed=7)
    assert (loaded.dice_mode, loaded.lr, loaded.arch, loaded.seed) == ("slice", 2e-4, "A2", 7)
    for bad in ({"lr_typo": 1}, {"dice_mode": "pixel"}, {"normalization": "minmax"}):
        with pytest.raises(ValueError):
            TrainConfig.from_dict(bad)


def test_repository_configs_and_queues_parse():
    configs = sorted((index.REPO_ROOT / "configs" / "train").glob("*.toml"))
    queues = sorted((index.REPO_ROOT / "configs" / "queue").glob("*.toml"))
    assert configs and queues
    for path in configs:
        TrainConfig.load(path)
    for path in queues:
        spec = tomllib.loads(path.read_text())
        names = [
            TrainConfig.load(index.REPO_ROOT / spec["config"], **r).experiment_name
            for r in spec["runs"]
        ]
        assert len(names) == len(set(names)), f"duplicate experiments in {path.name}"


# --- train loop on synthetic data -----------------------------------------------------------


def synthetic_arrays(seed=0):
    """4 train slices (2 patients), 4 validation slices (2 patients), 2 test slices."""
    rng = np.random.default_rng(seed)
    subset = ["train"] * 4 + ["validation"] * 4 + ["test"] * 2
    patients = ["t0", "t0", "t1", "t1", "v0", "v0", "v1", "v1", "x0", "x0"]
    masks = np.zeros((10, 256, 256), np.uint8)
    masks[::2, 100:140, 90:150] = 1
    images = rng.integers(0, 120, (10, 3, 256, 256), dtype=np.uint8)
    images[:, 1][masks.astype(bool)] = 230  # bright "lesion" on FLAIR
    return {
        "images": images,
        "masks": masks,
        "patient_id": np.array(patients),
        "slice_index": np.arange(10),
        "subset": np.array(subset),
        "fingerprint": np.array("synthetic"),
    }


def test_train_saves_checkpoints_updates_weights_and_skips_test(tmp_path):
    cfg = TrainConfig(arch="A5", seed=0, **FAST)
    summary = train(cfg, tmp_path, arrays=synthetic_arrays(), device="cpu", log=quiet)
    assert summary["status"] == "completed" and summary["stop_reason"] == "max_epochs"
    for name in ("config.json", "env.json", "git.txt", "metrics.jsonl", "best.pt", "last.pt"):
        assert (tmp_path / name).exists(), name
    records = read_metrics(tmp_path)
    assert [r["epoch"] for r in records] == [1, 2]
    assert all(isinstance(r["gamma"], float) for r in records)  # A5 logs γ every epoch
    assert set(records[0]["validation"]["per_patient_dice"]) == {"v0", "v1"}  # never test
    assert "classification" in records[0]["validation"] and "cls" in records[0]["train"]
    model, ckpt = load_checkpoint(tmp_path / "best.pt")
    assert not model.training and ckpt["epoch"] == summary["best_epoch"]
    assert (
        ckpt["data"]["dataset_fingerprint"] == "synthetic" and ckpt["train_config"]["arch"] == "A5"
    )
    assert ckpt["preprocess"]["normalization"] == "slice_zscore"
    seed_everything(0)
    fresh = build_model("A5").state_dict()
    last = torch.load(tmp_path / "last.pt", weights_only=True)
    assert last["epoch"] == 2 and "optimizer" in last and "rng" in last
    assert any(not torch.equal(fresh[k], v) for k, v in last["state_dict"].items())


def test_resume_reproduces_uninterrupted_run(tmp_path):
    cfg = TrainConfig(arch="A1", seed=1, **{**FAST, "max_epochs": 3})
    arrays = synthetic_arrays()
    train(cfg, tmp_path / "full", arrays=arrays, device="cpu", log=quiet)
    stop = tmp_path / "STOP_NOW"
    stop.touch()
    part = train(cfg, tmp_path / "part", arrays=arrays, device="cpu", stop_file=stop, log=quiet)
    assert part["status"] == "interrupted" and part["epochs_completed"] == 1
    stop.unlink()
    done = train(cfg, tmp_path / "part", arrays=arrays, device="cpu", resume=True, log=quiet)
    assert done["status"] == "completed" and done["epochs_completed"] == 3
    assert "resume@1" in (tmp_path / "part" / "git.txt").read_text()
    a = torch.load(tmp_path / "full" / "last.pt", weights_only=True)
    b = torch.load(tmp_path / "part" / "last.pt", weights_only=True)
    for key, value in a["state_dict"].items():
        assert torch.equal(value, b["state_dict"][key]), key  # single-process loader: exact
    keys = ("epoch", "lr", "train", "validation", "best_epoch")  # all but wall-clock times
    full, resumed = (read_metrics(tmp_path / d) for d in ("full", "part"))
    assert [{k: r[k] for k in keys} for r in full] == [{k: r[k] for k in keys} for r in resumed]
    with pytest.raises(ValueError, match="different config"):
        train(TrainConfig(arch="A1", seed=1, **FAST), tmp_path / "part", arrays=arrays, resume=True)


def test_nonfinite_loss_stops_and_records_failure(tmp_path, monkeypatch):
    def nan_loss(seg_logits, *args, **kwargs):
        return seg_logits.float().mean() * float("nan"), {}

    monkeypatch.setattr(engine, "training_loss", nan_loss)
    with pytest.raises(NonFiniteLossError):
        train(
            TrainConfig(arch="A1", seed=0, **FAST), tmp_path, arrays=synthetic_arrays(), log=quiet
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and "NonFiniteLossError" in summary["error"]


def test_evaluate_does_not_change_weights():
    from brainsight.data import LGGSliceDataset, PreprocessConfig, build_loaders

    ds = LGGSliceDataset(synthetic_arrays(), "validation", PreprocessConfig())
    loader = build_loaders({"validation": ds}, batch_size=2)["validation"]
    model = build_model("A2").train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    metrics = evaluate(model, loader, TrainConfig(precision="fp32"), torch.device("cpu"))
    assert not model.training and metrics["slices"] == 4
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_queue_lock_is_exclusive(tmp_path, monkeypatch):
    from brainsight.training import queue

    monkeypatch.setenv("BRAINSIGHT_RUNS_DIR", str(tmp_path))
    held = queue.acquire_lock(tmp_path / "queue" / "queue.lock")
    assert held is not None and queue.queue_running()
    assert queue.acquire_lock(tmp_path / "queue" / "queue.lock") is None
    held.close()
    assert not queue.queue_running()
    assert queue.run_status(None) == "new"
