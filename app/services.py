"""Cached access to runs, checkpoints, models, validation examples and evidence.

All Streamlit caching lives here. PyTorch is imported only by the functions that need a model, so
the Research Results page works from JSON artifacts alone.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from brainsight import experiments

EVIDENCE = experiments.REPO_ROOT / "docs" / "evidence"
QUEUE_PLAN = experiments.REPO_ROOT / "configs" / "queue" / "m5_main.toml"
MAX_MODELS = 2  # bounded model cache: at most two networks held in memory at once
# Initial selection (D-033): A2 is within 0.0002 of A3 in mean validation patient Dice with fewer
# parameters, higher global Dice and fewer empty-slice false positives. A practical default, not a
# claim that A2 is better; every architecture stays selectable.
DEFAULT_ARCH = "A2"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


@st.cache_data(ttl=10, show_spinner=False)
def _runs(root: str) -> list[dict]:
    return experiments.discover_runs(Path(root))


@st.cache_data(ttl=10, show_spinner=False)
def _active(root: str) -> bool:
    return experiments.training_active(Path(root), rows=_runs(root))


def runs() -> list[dict]:
    return _runs(str(experiments.runs_root()))  # keyed by directory: BRAINSIGHT_RUNS_DIR may change


def training_active() -> bool:
    return _active(str(experiments.runs_root()))


def queue() -> list[dict]:
    return experiments.queue_status()


@st.cache_data(show_spinner=False)
def evidence(name: str) -> dict | None:
    try:
        return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def metrics(run_dir: str) -> list[dict]:
    """Not cached: a running run's history grows every epoch."""
    return experiments.read_metrics(run_dir)


def checkpoint_kind(row: dict) -> str:
    if row["development"]:
        return "development"
    return "completed" if row["status"] == "completed" else "incomplete"


def checkpoints(include_all: bool = False) -> list[dict]:
    """Loadable checkpoints; by default only completed runs of the frozen M5 configuration."""
    rows = [r for r in runs() if experiments.loadable(r)]
    if not include_all:
        rows = [r for r in rows if checkpoint_kind(r) == "completed"]
    return sorted(rows, key=lambda r: (str(r["arch"]), r["development"], r["seed"] or 0))


def best_checkpoint(rows: list[dict], arch: str) -> dict | None:
    """The checkpoint of ``arch`` with the highest validation patient Dice (M5 selection rule)."""
    group = [r for r in rows if r["arch"] == arch]
    return max(group, key=lambda r: r["best_patient_dice"] or -1.0, default=None)


def checkpoint_label(row: dict, arch: bool = True) -> str:
    dice = row["best_patient_dice"]
    dice = "—" if dice is None else f"{dice:.4f}"
    kind = checkpoint_kind(row)
    extra = "" if kind == "completed" else f" · {kind} ({row['variant']})"
    head = f"{row['arch']} · " if arch else ""
    return f"{head}s{row['seed']} · ep {row['best_epoch']} · val {dice}{extra}"


@st.cache_resource(max_entries=MAX_MODELS, show_spinner=False)
def _load(path: str, mtime_ns: int, device: str):
    from brainsight.inference import load_model

    return load_model(path, device)


def load(row: dict, device: str = "cpu"):
    """Load the ``best.pt`` of a discovered run. Only files below ``runs/`` are ever loaded; the
    app has no checkpoint upload, and loading uses ``torch.load(weights_only=True)``."""
    path = (Path(row["run_dir"]) / "best.pt").resolve()
    if not path.is_relative_to(experiments.runs_root()):
        raise ValueError(f"refusing a checkpoint outside the runs directory: {path}")
    loaded = _load(str(path), path.stat().st_mtime_ns, device)
    expected = experiments.manifest_sha256(path)
    if expected and loaded.provenance["checkpoint_sha256"] != expected:
        _load.clear()
        raise ValueError(f"{path.name} does not match the SHA-256 in {experiments.MANIFEST}")
    return loaded


def gpu_status() -> tuple[bool, str]:
    """GPU inference is offered only when no training is running and CUDA is present."""
    if training_active():
        return False, "locked while training is active"
    import torch

    if not torch.cuda.is_available():
        return False, "no CUDA device"
    return True, torch.cuda.get_device_name(0)


def infer(loaded, image, attention: bool, repeats: int = 1):
    """``(prediction at threshold 0.5, median latency ms)``: one untimed warm-up, then
    ``repeats`` timed forward passes (preprocessing included, model loading excluded)."""
    from brainsight.inference import predict

    pred = predict(loaded, image, attention=attention)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        pred = predict(loaded, image, attention=attention)
        times.append((time.perf_counter() - start) * 1000)
    return pred, statistics.median(times)


def at_threshold(pred, threshold: float):
    """Same prediction with the mask re-derived from its probabilities (no new inference)."""
    if threshold == pred.threshold:
        return pred
    return replace(pred, mask=pred.probability > threshold, threshold=threshold)


@st.cache_data(show_spinner="Indexing validation slices of the frozen split …")
def examples():
    from brainsight.examples import validation_slices

    return validation_slices()


@st.cache_data(max_entries=32, show_spinner=False)
def example(image_path: str, mask_path: str):
    from brainsight.examples import load_example

    return load_example(image_path, mask_path)


def pick_example(key: str, annotated_default: bool = True):
    """Patient / slice pickers for the validation subset: ``(row, image, truth)``, or None when the
    filter leaves no slice. Raises when the dataset is missing or does not match the split."""
    df = examples()
    only = st.toggle("Annotated slices only", value=annotated_default, key=f"{key}_ann")
    view = df[df["annotated_px"] > 0] if only else df
    patients = sorted(view["patient_id"].unique())
    if not patients:
        return None
    patient = st.selectbox("Validation patient", patients, key=f"{key}_pid")
    rows = view[view["patient_id"] == patient].sort_values("slice_index")
    labels = {
        int(r.slice_index): f"slice {r.slice_index:>3} · annotated {r.annotated_px:,} px²"
        for r in rows.itertuples()
    }
    idx = st.selectbox("Slice", list(labels), format_func=labels.get, key=f"{key}_slice")
    row = rows[rows["slice_index"] == idx].iloc[0]
    image, truth = example(row["image_path"], row["mask_path"])
    return row, image, truth


def local_llm():
    """``(provider, None)`` for a local OpenAI-compatible server (Ollama), or ``(None, reason)``.

    Defaults to Ollama on this machine with qwen3:8b; ``BRAINSIGHT_LLM_*`` may override. Only
    loopback addresses are accepted: findings never leave the computer from the app.
    """
    from brainsight.reporting import OpenAICompatibleProvider

    base = os.environ.get("BRAINSIGHT_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    model = os.environ.get("BRAINSIGHT_LLM_MODEL", "qwen3:8b")
    if urlparse(base).hostname not in LOCAL_HOSTS:
        return None, f"{base} is not a local address; the app sends findings only to a local model"
    timeout = float(os.environ.get("BRAINSIGHT_LLM_TIMEOUT", "120"))
    return OpenAICompatibleProvider(base, model, None, timeout), None


def verified_checkpoint(arch: str) -> dict | None:
    """Check the whole export before deserializing any model."""
    root = experiments.runs_root()
    if experiments.verify_bundle(root):
        raise ValueError("Model bundle missing or damaged. Verify checkpoints/m5 before analysis.")
    manifest = json.loads((root / experiments.MANIFEST).read_text(encoding="utf-8"))
    exported = {r["run_dir"] for r in manifest["runs"] if r["arch"] == arch}
    for row in checkpoints():
        folder = Path(row["run_dir"])
        if (
            row["arch"] == arch
            and folder.name in exported
            and experiments.manifest_sha256(folder / "best.pt")
        ):
            return row
    return None
