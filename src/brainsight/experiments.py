"""Read-only view of training artifacts under ``runs/`` (no PyTorch import; safe during training).

Tolerates partially written files: a run that is still training, was killed, or ends with a
truncated metrics line is reported as such, never as completed. Nothing here writes to ``runs/``.

Statuses: ``completed`` | ``interrupted`` | ``failed`` (from ``summary.json``), ``running``
(the queue's current run, or recently written without a queue), ``incomplete`` (no summary,
not running: killed), ``unreadable`` (missing or corrupt ``config.json``).
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FINISHED = ("completed", "interrupted", "failed")
MANIFEST = "MANIFEST.json"  # written by scripts/export_models.py at the root of a model bundle
STALE_S = 900  # shortcut: without a queue lock, no metrics write for 15 min means not running


def runs_root() -> Path:
    """Same rule as ``training.engine.runs_dir`` without importing PyTorch (D-027)."""
    return Path(os.environ.get("BRAINSIGHT_RUNS_DIR", REPO_ROOT / "runs")).resolve()


def _json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def read_metrics(run_dir: str | Path) -> list[dict]:
    """Epoch records of ``metrics.jsonl``; stops at the first unparsable (still written) line."""
    try:
        lines = (Path(run_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            break
    return records


def queue_active(root: Path | None = None) -> bool:
    """True while a queue process holds ``runs/queue/queue.lock`` (the lock of training.queue)."""
    lock = (root or runs_root()) / "queue" / "queue.lock"
    if not lock.exists():
        return False
    with open(lock, "rb+") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            return True
    return False


def queue_status(root: Path | None = None) -> list[dict]:
    """Every ``runs/queue/*_status.json`` that parses (written atomically by the queue)."""
    paths = sorted(((root or runs_root()) / "queue").glob("*_status.json"))
    return [s for p in paths if (s := _json(p)) is not None]


def _running(run: Path, current: set[Path], active: bool) -> bool:
    if active:
        return run.resolve() in current
    try:
        return time.time() - (run / "metrics.jsonl").stat().st_mtime < STALE_S
    except OSError:
        return False


def discover_runs(root: Path | None = None) -> list[dict]:
    """One row per run directory (any depth below ``root`` that holds a ``config.json``)."""
    root = root or runs_root()
    active = queue_active(root)
    current = {
        Path(s["current"]["run_dir"]).resolve()
        for s in queue_status(root)
        if s.get("state") == "running" and isinstance(s.get("current"), dict)
    }
    rows = []
    for config_path in sorted(root.glob("**/config.json")):
        run = config_path.parent
        config = _json(config_path) or {}
        summary = _json(run / "summary.json")
        records = read_metrics(run)
        tc = config.get("train_config") or {}
        if not tc:
            status = "unreadable"
        elif summary:
            status = summary.get("status", "unreadable")
        elif _running(run, current, active):
            status = "running"
        else:
            status = "incomplete"
        last = records[-1] if records else {}
        epoch_s = [r["time_s"]["epoch"] for r in records if "time_s" in r]
        rows.append(
            {
                "experiment": config.get("experiment", run.name),
                "run_dir": str(run),
                "arch": tc.get("arch"),
                "seed": tc.get("seed"),
                "variant": tc.get("variant"),
                "development": tc.get("variant") != "main",
                "status": status,
                "epochs": last.get("epoch", 0),
                "best_epoch": (summary or last).get("best_epoch"),
                "best_patient_dice": (summary or last).get("best_patient_dice"),
                "best_validation": (summary or {}).get("best_validation"),
                "stop_reason": (summary or {}).get("stop_reason"),
                "error": (summary or {}).get("error"),
                "train_time_h": sum(epoch_s) / 3600 if epoch_s else None,
                "median_epoch_s": statistics.median(epoch_s) if epoch_s else None,
                "has_best": (run / "best.pt").exists(),
                "model_config": config.get("model_config"),
            }
        )
    return rows


def loadable(row: dict) -> bool:
    """A run whose ``best.pt`` is final: never a running run (its best.pt may still change)."""
    return row["has_best"] and row["status"] not in ("running", "unreadable")


def training_active(root: Path | None = None, rows: list[dict] | None = None) -> bool:
    """A queue holds its lock or some run is still being written."""
    rows = discover_runs(root) if rows is None else rows
    return queue_active(root) or any(r["status"] == "running" for r in rows)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(path: str | Path, root: Path | None = None) -> str | None:
    """SHA-256 that the bundle manifest records for ``path``; None without a manifest entry."""
    root = root or runs_root()
    files = (_json(root / MANIFEST) or {}).get("files") or {}
    try:
        key = Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return None
    return (files.get(key) or {}).get("sha256")


def verify_bundle(root: Path | None = None) -> list[str]:
    """Problems found by re-hashing every file listed in the bundle manifest ([] = intact)."""
    root = root or runs_root()
    manifest = _json(root / MANIFEST)
    if manifest is None:
        return [f"no readable {MANIFEST} in {root}"]
    problems = []
    for rel, entry in (manifest.get("files") or {}).items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif path.stat().st_size != entry.get("bytes") or sha256(path) != entry.get("sha256"):
            problems.append(f"changed: {rel}")
    return problems
