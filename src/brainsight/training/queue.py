"""Sequential experiment queue: one GPU run at a time, each in its own child process.

Queue file (TOML)::

    name = "m5_main"
    config = "configs/train/m5_main.toml"   # repo-relative base TrainConfig
    budget_hours = 12.0                     # no new run starts after this much queue time
    runs = [{arch = "A1", seed = 42}, ...]  # per-run overrides of the base config

State lives in ``<runs>/queue/``: ``queue.lock`` (held by the running queue: no duplicates),
``<name>_status.json``, ``<name>.log``. Control files: ``STOP`` (stop after the current run),
``STOP_NOW`` (current run saves ``last.pt`` after its epoch and the queue stops). Re-launching the
same queue skips completed runs, resumes an interrupted one, and skips failed ones (no restart loop)
unless ``retry_failed``. Two consecutive failures abort the queue.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from brainsight.data import index
from brainsight.training.engine import TrainConfig, _write_json, read_metrics, runs_dir


def queue_dir() -> Path:
    return runs_dir() / "queue"


def acquire_lock(path: Path):
    """Exclusive OS lock held for the life of the process (released by the OS on exit or crash)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")  # noqa: SIM115 - kept open on purpose
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def queue_running() -> bool:
    handle = acquire_lock(queue_dir() / "queue.lock")
    if handle is None:
        return True
    handle.close()
    return False


def find_run(name: str) -> Path | None:
    """Latest run directory ``<timestamp>_<name>`` (pilot and main variants have distinct names)."""
    matches = sorted(p for p in runs_dir().glob(f"*_{name}") if p.is_dir())
    return matches[-1] if matches else None


def run_status(run_dir: Path | None) -> str:
    """completed | interrupted | failed | partial (last.pt, no summary: killed) | new."""
    if run_dir is None:
        return "new"
    summary = run_dir / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text(encoding="utf-8"))["status"]
    return "partial" if (run_dir / "last.pt").exists() else "new"


def _keep_awake() -> None:
    if os.name == "nt":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this thread lives
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def run_queue(queue_file: str | Path, retry_failed: bool = False) -> dict:
    queue_file = Path(queue_file)
    with open(queue_file, "rb") as handle:
        spec = tomllib.load(handle)
    qdir = queue_dir()
    lock = acquire_lock(qdir / "queue.lock")
    if lock is None:
        raise SystemExit(f"another queue is running ({qdir / 'queue.lock'} is held); not starting")
    for control in ("STOP", "STOP_NOW"):
        (qdir / control).unlink(missing_ok=True)  # launching means: run
    _keep_awake()
    base = index.REPO_ROOT / spec["config"]
    budget = spec.get("budget_hours")
    status_path, log_path = qdir / f"{spec['name']}_status.json", qdir / f"{spec['name']}.log"
    started = time.time()
    status = {
        "queue": spec["name"],
        "queue_file": str(queue_file),
        "pid": os.getpid(),
        "started": datetime.now().isoformat(timespec="seconds"),
        "state": "running",
        "budget_hours": budget,
        "current": None,
        "done": [],
    }

    def log(message: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as out:
            out.write(line + "\n")

    def save(**updates) -> None:
        status.update(updates, elapsed_hours=round((time.time() - started) / 3600, 3))
        _write_json(status_path, status)

    log(f"queue {spec['name']} started, pid {os.getpid()}, {len(spec['runs'])} runs")
    save()
    failures = 0
    for item in spec["runs"]:
        cfg = TrainConfig.load(base, **item)
        name = cfg.experiment_name
        run_dir = find_run(name)
        state = run_status(run_dir)
        if state == "completed" or (state == "failed" and not retry_failed):
            status["done"].append({"experiment": name, "status": state, "run_dir": str(run_dir)})
            log(f"skip {name}: {state}")
            save()
            continue
        if (qdir / "STOP").exists() or (qdir / "STOP_NOW").exists():
            save(state="stopped", current=None)
            log("STOP file found; queue stopped")
            break
        if budget is not None and time.time() - started >= budget * 3600:
            save(state="budget_exhausted", current=None)
            log(f"budget of {budget} h used; queue stopped")
            break
        if state == "new" and run_dir is None:
            run_dir = runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        values = {k: v if isinstance(v, str) else json.dumps(v) for k, v in item.items()}
        overrides = [arg for k, v in values.items() for arg in ("--set", f"{k}={v}")]
        cmd = [sys.executable, "-m", "brainsight.training", "run", "--config", str(base)]
        cmd += [*overrides, "--run-dir", str(run_dir), "--resume", "--stop-file"]
        cmd += [str(qdir / "STOP_NOW")]
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as out:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            proc = subprocess.Popen(
                cmd, stdout=out, stderr=subprocess.STDOUT, cwd=index.REPO_ROOT, env=env
            )
            current = {"experiment": name, "run_dir": str(run_dir), "child_pid": proc.pid}
            save(current=current | {"started": datetime.now().isoformat(timespec="seconds")})
            log(f"start {name} ({state}) pid {proc.pid} -> {run_dir}")
            code = proc.wait()
        state = run_status(run_dir)
        records = read_metrics(run_dir)
        status["done"].append(
            {
                "experiment": name,
                "status": state,
                "exit_code": code,
                "run_dir": str(run_dir),
                "epochs": records[-1]["epoch"] if records else 0,
            }
        )
        log(f"end {name}: {state} (exit {code})")
        save(current=None)
        if state == "interrupted":
            save(state="stopped")
            log("run interrupted by STOP_NOW; queue stopped")
            break
        failures = failures + 1 if state != "completed" else 0
        if failures >= 2:
            save(state="aborted")
            log("two consecutive failures; queue aborted")
            break
    else:
        save(state="finished")
        log("queue finished")
    lock.close()
    return status


def print_status() -> None:
    """Human-readable queue and current-run progress (reads files only)."""
    qdir = queue_dir()
    print(f"queue process running: {queue_running()}")
    for path in sorted(qdir.glob("*_status.json")):
        status = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"\n[{status['queue']}] state={status['state']} pid={status['pid']} "
            f"started={status['started']} elapsed={status.get('elapsed_hours')} h"
        )
        for done in status["done"]:
            print(f"  {done['status']:<11} {done['experiment']}  epochs={done.get('epochs', '-')}")
        current = status.get("current")
        if current:
            records = read_metrics(Path(current["run_dir"]))
            last = records[-1] if records else None
            print(f"  RUNNING     {current['experiment']}  child pid {current['child_pid']}")
            if last:
                print(
                    f"              epoch {last['epoch']}  val pDice "
                    f"{last['validation']['patient_dice']:.4f}  best "
                    f"{last['best_patient_dice']:.4f}@{last['best_epoch']}  "
                    f"{last['time_s']['epoch']:.1f} s/epoch"
                )
