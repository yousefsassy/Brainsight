"""Run discovery for the app: statuses, partial files, queue lock (no PyTorch needed)."""

from __future__ import annotations

import json
import os
import time

from brainsight import experiments


def make_run(root, name, *, summary=None, records=(), variant="main", tail="", age_s=0):
    run = root / name
    run.mkdir(parents=True)
    tc = {"arch": "A1", "seed": 42, "variant": variant}
    (run / "config.json").write_text(json.dumps({"experiment": name, "train_config": tc}))
    lines = "".join(json.dumps(r) + "\n" for r in records) + tail
    (run / "metrics.jsonl").write_text(lines)
    (run / "best.pt").write_bytes(b"")
    if summary:
        (run / "summary.json").write_text(json.dumps(summary))
    if age_s:
        old = time.time() - age_s
        os.utime(run / "metrics.jsonl", (old, old))
    return run


def epoch(n, best=1, dice=0.5):
    return {"epoch": n, "best_epoch": best, "best_patient_dice": dice, "time_s": {"epoch": 10.0}}


def test_statuses_and_partial_metrics(tmp_path):
    make_run(
        tmp_path, "a_done", summary={"status": "completed", "best_epoch": 2}, records=[epoch(1)]
    )
    make_run(
        tmp_path, "b_failed", summary={"status": "failed", "error": "boom"}, records=[epoch(1)]
    )
    make_run(tmp_path, "c_killed", records=[epoch(1)], age_s=3600)
    make_run(tmp_path, "d_live", records=[epoch(1), epoch(2, 2, 0.6)], tail='{"epoch": 3, "tr')
    make_run(tmp_path, "e_pilot", summary={"status": "completed"}, variant="p1")
    (tmp_path / "f_broken").mkdir()
    (tmp_path / "f_broken" / "config.json").write_text("{not json")

    rows = {r["experiment"]: r for r in experiments.discover_runs(tmp_path)}
    status = {k: r["status"] for k, r in rows.items()}
    assert status == {
        "a_done": "completed",
        "b_failed": "failed",
        "c_killed": "incomplete",
        "d_live": "running",
        "e_pilot": "completed",
        "f_broken": "unreadable",
    }
    live = rows["d_live"]
    assert live["epochs"] == 2 and live["best_patient_dice"] == 0.6  # truncated line ignored
    assert rows["e_pilot"]["development"] and not rows["a_done"]["development"]
    assert not experiments.loadable(live)  # a running run's best.pt may still change
    assert experiments.loadable(rows["c_killed"]) and experiments.loadable(rows["a_done"])
    assert experiments.training_active(tmp_path)  # the live run counts


def test_read_metrics_missing_file(tmp_path):
    assert experiments.read_metrics(tmp_path / "nope") == []


def test_queue_lock_detection(tmp_path):
    assert not experiments.queue_active(tmp_path)  # no lock file: nothing created either
    assert not (tmp_path / "queue").exists()
    lock = tmp_path / "queue" / "queue.lock"
    lock.parent.mkdir()
    lock.write_text("")
    assert not experiments.queue_active(tmp_path)  # file present, nobody holds it
    with open(lock, "a+") as handle:  # same locking as training.queue.acquire_lock
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert experiments.queue_active(tmp_path)


def test_queue_current_run_is_running_even_when_quiet(tmp_path, monkeypatch):
    run = make_run(tmp_path, "g_slow", records=[epoch(1)], age_s=3600)
    (tmp_path / "queue").mkdir()
    status = {"queue": "q", "state": "running", "current": {"run_dir": str(run)}}
    (tmp_path / "queue" / "q_status.json").write_text(json.dumps(status))
    monkeypatch.setattr(experiments, "queue_active", lambda root=None: True)
    assert experiments.discover_runs(tmp_path)[0]["status"] == "running"


def test_bundle_manifest_detects_changes(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    weights = run / "best.pt"
    weights.write_bytes(b"weights")
    rel = "run1/best.pt"
    entry = {"bytes": weights.stat().st_size, "sha256": experiments.sha256(weights)}
    (tmp_path / experiments.MANIFEST).write_text(json.dumps({"files": {rel: entry}}))
    assert experiments.verify_bundle(tmp_path) == []
    assert experiments.manifest_sha256(weights, tmp_path) == entry["sha256"]
    assert experiments.manifest_sha256(tmp_path / "other.pt", tmp_path) is None
    weights.write_bytes(b"weightz")
    assert experiments.verify_bundle(tmp_path) == [f"changed: {rel}"]
    weights.unlink()
    assert experiments.verify_bundle(tmp_path) == [f"missing: {rel}"]
    assert experiments.verify_bundle(tmp_path / "run1")[0].startswith("no readable")
