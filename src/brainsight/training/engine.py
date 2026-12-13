"""Training engine for A1–A5 (M4): config, train/validate loop, checkpoints and resume.

Run directory (EXPERIMENTAL_PROTOCOL.md §7): ``config.json`` (resolved config, data identity),
``env.json``, ``git.txt``, ``metrics.jsonl`` (one record per epoch), ``best.pt`` (weights and
metadata, selected on validation patient macro-Dice), ``last.pt`` (full training state for resume),
``summary.json`` (status and best result). The test subset is never loaded here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import time
import tomllib
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from brainsight.data import LGGSliceDataset, PreprocessConfig, build_loaders, index, load_cache
from brainsight.models import ARCHITECTURES, build_model, resolve_arch
from brainsight.reproducibility import environment_report, seed_everything
from brainsight.training.losses import DICE_MODES, training_loss
from brainsight.training.metrics import (
    classification_metrics,
    confusion_counts,
    segmentation_metrics,
)

CHECKPOINT_FORMAT = 1
NORMALIZATIONS = ("slice_zscore", "unit")  # LGGSliceDataset._normalize


def runs_dir() -> Path:
    """``$BRAINSIGHT_RUNS_DIR`` (default ``<repo>/runs``, git-ignored)."""
    return Path(os.environ.get("BRAINSIGHT_RUNS_DIR", index.REPO_ROOT / "runs")).resolve()


class NonFiniteLossError(RuntimeError):
    """A training loss was NaN or infinite; the run stops and is recorded as failed."""


@dataclass(frozen=True)
class TrainConfig:
    """One experiment. Defaults are the M4 brief; the frozen M5 values live in configs/train/."""

    arch: str = "A1"
    seed: int = 42
    variant: str = "main"
    normalization: str = "slice_zscore"
    dice_mode: str = "batch"
    dice_smooth: float = 1.0
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    cls_weight: float = 0.3  # A5 only (λ, fixed a priori)
    lr: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 16
    num_workers: int = 2
    max_epochs: int = 100
    early_stopping_patience: int = 15
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    threshold: float = 0.5
    precision: str = "bf16"  # "bf16" autocast on CUDA | "fp32"
    deterministic: bool = True

    def __post_init__(self):
        object.__setattr__(self, "arch", resolve_arch(self.arch))
        if self.dice_mode not in DICE_MODES:
            raise ValueError(f"dice_mode must be one of {DICE_MODES}")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("precision must be 'bf16' or 'fp32'")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")

    @property
    def experiment_name(self) -> str:
        code = ARCHITECTURES[self.arch].code_name
        return f"{self.arch.lower()}-{code}__{self.variant}__s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown training config keys: {unknown}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> TrainConfig:
        """TOML file (flat keys, D-007) with keyword overrides applied on top."""
        data = {}
        if path:
            with open(path, "rb") as handle:
                data = tomllib.load(handle)
        return cls.from_dict({**data, **overrides})


@dataclass
class EarlyStopping:
    """Best-score tracker on a maximized metric. Ties keep the earlier epoch (protocol §4)."""

    patience: int
    best_score: float = -math.inf
    best_epoch: int = 0
    bad_epochs: int = 0

    def step(self, epoch: int, score: float) -> bool:
        """Record one validation score; True if it is a new best (NaN never is)."""
        if score > self.best_score:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def git_state() -> dict:
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=index.REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def data_identity(arrays: dict) -> dict:
    return {
        "dataset_fingerprint": str(arrays["fingerprint"]),
        "split_id": index.SPLIT_PATH.stem,
        "split_sha256": hashlib.sha256(index.SPLIT_PATH.read_bytes()).hexdigest(),
    }


def _autocast(device: torch.device, cfg: TrainConfig):
    on = cfg.precision == "bf16" and device.type == "cuda"
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=on)


def _loss(out, mask, label, cfg: TrainConfig):
    return training_loss(
        out.seg_logits,
        mask,
        out.cls_logits,
        label,
        dice_mode=cfg.dice_mode,
        dice_smooth=cfg.dice_smooth,
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        cls_weight=cfg.cls_weight,
    )


def _inputs(batch: dict, device: torch.device):
    return (batch[k].to(device, non_blocking=True) for k in ("image", "mask", "label"))


def train_one_epoch(model, loader, optimizer, cfg: TrainConfig, device: torch.device) -> dict:
    model.train()
    sums, n, steps = defaultdict(float), 0, 0
    bad = torch.zeros((), dtype=torch.long, device=device)  # on-device: no host sync per step
    for batch in loader:
        x, mask, label = _inputs(batch, device)
        with _autocast(device, cfg):
            out = model(x)
        loss, parts = _loss(out, mask, label, cfg)  # float32: logits are cast inside
        bad += (~torch.isfinite(loss.detach())).long()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for k, v in parts.items():
            sums[k] += v.detach() * len(x)
        n, steps = n + len(x), steps + 1
    if bad.item():  # raised before validation, so no checkpoint of this epoch is ever written
        raise NonFiniteLossError(f"non-finite loss in {bad.item()} of {steps} steps")
    return {k: float(v / n) for k, v in sums.items()} | {"slices": n}


@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig, device: torch.device) -> dict:
    """Validation metrics at ``cfg.threshold``; patient macro-Dice is the selection score."""
    model.eval()
    sums, n = defaultdict(float), 0
    counts, patients, probs, labels = [], [], [], []
    for batch in loader:
        x, mask, label = _inputs(batch, device)
        with _autocast(device, cfg):
            out = model(x)
        _, parts = _loss(out, mask, label, cfg)
        for k, v in parts.items():
            sums[k] += v * len(x)
        n += len(x)
        counts.append(confusion_counts(out.seg_logits, mask, cfg.threshold).cpu())
        patients += list(batch["patient_id"])
        if out.cls_logits is not None:
            probs.append(torch.sigmoid(out.cls_logits.float()).flatten().cpu())
            labels.append(label.flatten().cpu())
    metrics = segmentation_metrics(torch.cat(counts).numpy(), patients)
    metrics["loss"] = {k: float(v / n) for k, v in sums.items()}  # batch Dice: informative only
    if probs:
        metrics["classification"] = classification_metrics(
            torch.cat(probs).numpy(), torch.cat(labels).numpy(), cfg.threshold
        )
    return metrics


def _rng_state(train_loader) -> dict:
    name, keys, pos, has_gauss, cached = np.random.get_state()  # noqa: NPY002
    return {
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), pos, has_gauss, cached],  # plain types: weights_only load
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_loader": train_loader.generator.get_state(),
    }


def _set_rng_state(state: dict, train_loader) -> None:
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, np.uint32), pos, has_gauss, cached))  # noqa: NPY002
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    train_loader.generator.set_state(state["train_loader"])


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_metrics(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """``(model in eval mode, checkpoint dict)`` from ``best.pt``/``last.pt``.

    ``checkpoint["preprocess"]`` is the PreprocessConfig the model was trained with (use it for
    inference); ``checkpoint["metrics"]`` holds the validation metrics of that epoch.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def _summary(run_dir: Path, cfg: TrainConfig, status: str, reason, stopper, error=None) -> dict:
    records = read_metrics(run_dir)
    best = next((r for r in records if r["epoch"] == stopper.best_epoch), None)
    epoch_s = [r["time_s"]["epoch"] for r in records]
    summary = {
        "experiment": cfg.experiment_name,
        "status": status,  # completed | interrupted | failed
        "stop_reason": reason,
        "epochs_completed": records[-1]["epoch"] if records else 0,
        "best_epoch": stopper.best_epoch,
        "best_patient_dice": stopper.best_score if records else None,
        "best_validation": best["validation"] if best else None,
        "median_epoch_s": statistics.median(epoch_s) if epoch_s else None,
        "train_time_h": sum(epoch_s) / 3600,
        "peak_gpu_mem_gib": max(
            (m for r in records if (m := r["gpu_mem_gib"]["max_allocated"]) is not None),
            default=None,
        ),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "error": error,
    }
    _write_json(run_dir / "summary.json", summary)
    return summary


def train(
    cfg: TrainConfig,
    run_dir: str | Path,
    *,
    arrays: dict | None = None,
    device: str | torch.device | None = None,
    resume: bool = False,
    stop_file: str | Path | None = None,
    log=print,
) -> dict:
    """Train one experiment into ``run_dir``; returns the summary written to ``summary.json``.

    ``resume=True`` continues from ``last.pt`` when it exists (same config required).
    ``stop_file``: if this file exists after an epoch, save and stop (status "interrupted").
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arrays = arrays if arrays is not None else load_cache()
    preprocess = PreprocessConfig(normalization=cfg.normalization)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    resuming = resume and last_path.exists()
    ckpt = torch.load(last_path, map_location="cpu", weights_only=True) if resuming else None
    if ckpt and ckpt["train_config"] != cfg.to_dict():
        raise ValueError(f"{last_path} was trained with a different config; start a new run")

    git = git_state()
    meta = {
        "experiment": cfg.experiment_name,
        "train_config": cfg.to_dict(),
        "preprocess": asdict(preprocess),
        "data": data_identity(arrays),
        "device": str(device),
    }
    if ckpt is None:
        for stale in (best_path, run_dir / "metrics.jsonl", run_dir / "summary.json"):
            stale.unlink(missing_ok=True)
        (run_dir / "git.txt").write_text(f"start {git['commit']} dirty={git['dirty']}\n")
        _write_json(run_dir / "env.json", environment_report())
    else:
        with open(run_dir / "git.txt", "a") as handle:
            handle.write(f"resume@{ckpt['epoch']} {git['commit']} dirty={git['dirty']}\n")

    seed_everything(cfg.seed, cfg.deterministic)
    subsets = ("train", "validation")  # never the test subset (protocol §6)
    datasets = {s: LGGSliceDataset(arrays, s, preprocess, train=s == "train") for s in subsets}
    loaders = build_loaders(datasets, cfg.batch_size, cfg.num_workers, cfg.seed)
    model = build_model(cfg.arch).to(device)
    meta["model_config"] = model.config.to_dict()
    _write_json(run_dir / "config.json", meta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience
    )
    stopper, start = EarlyStopping(cfg.early_stopping_patience), 0
    if ckpt is not None:
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        stopper = EarlyStopping(**ckpt["early_stopping"])
        start = ckpt["epoch"]
        _set_rng_state(ckpt["rng"], loaders["train"])
        # drop records written after the checkpoint (crash between the two writes)
        kept = [r for r in read_metrics(run_dir) if r["epoch"] <= start]
        lines = "".join(json.dumps(r) + "\n" for r in kept)
        (run_dir / "metrics.jsonl").write_text(lines, encoding="utf-8")
        log(f"resumed {cfg.experiment_name} at epoch {start} (best {stopper.best_score:.4f})")

    reason = "early_stopping" if stopper.should_stop else None
    try:
        for epoch in range(start + 1, cfg.max_epochs + 1):
            if reason:
                break
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            lr = optimizer.param_groups[0]["lr"]
            t0 = time.perf_counter()
            train_metrics = train_one_epoch(model, loaders["train"], optimizer, cfg, device)
            t1 = time.perf_counter()
            val = evaluate(model, loaders["validation"], cfg, device)
            t2 = time.perf_counter()
            score = val["patient_dice"]
            scheduler.step(score)
            improved = stopper.step(epoch, score)
            record = {
                "epoch": epoch,
                "lr": lr,
                "train": train_metrics,
                "validation": val,
                "improved": improved,
                "best_epoch": stopper.best_epoch,
                "best_patient_dice": stopper.best_score,
                "bad_epochs": stopper.bad_epochs,
                "gamma": model.transformer.gamma.item() if model.transformer is not None else None,
                "gpu_mem_gib": {
                    "max_allocated": torch.cuda.max_memory_allocated(device) / 2**30,
                    "max_reserved": torch.cuda.max_memory_reserved(device) / 2**30,
                }
                if device.type == "cuda"
                else {"max_allocated": None, "max_reserved": None},
            }
            base = {**meta, "format": CHECKPOINT_FORMAT, "git": git, "epoch": epoch}
            if improved:
                _atomic_save(
                    {**base, "kind": "best", "state_dict": model.state_dict(), "metrics": val},
                    best_path,
                )
            state = {
                **base,
                "kind": "last",
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "early_stopping": asdict(stopper),
                "rng": _rng_state(loaders["train"]),
                "metrics": val,
            }
            record["time_s"] = {"train": t1 - t0, "validation": t2 - t1}
            with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as handle:
                record["time_s"]["epoch"] = time.perf_counter() - t0  # before the checkpoint write
                handle.write(json.dumps(record) + "\n")
            _atomic_save(state, last_path)
            log(
                f"{cfg.experiment_name} epoch {epoch}/{cfg.max_epochs} "
                f"loss {train_metrics['seg']:.4f} | val pDice {score:.4f} gDice "
                f"{val['global_dice']:.4f} | best {stopper.best_score:.4f}@{stopper.best_epoch} "
                f"| lr {lr:.1e} | {record['time_s']['epoch']:.1f}s"
                + (f" | gamma {record['gamma']:+.4f}" if record["gamma"] is not None else "")
            )
            if stopper.should_stop:
                reason = "early_stopping"
                break
            if stop_file and Path(stop_file).exists():
                reason = "stop_requested"
                break
        reason = reason or "max_epochs"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        _summary(run_dir, cfg, status, type(exc).__name__, stopper, traceback.format_exc())
        raise
    status = "interrupted" if reason == "stop_requested" else "completed"
    return _summary(run_dir, cfg, status, reason, stopper)
