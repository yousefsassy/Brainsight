"""Inference-only model bundle for teammates, and its integrity check (no PyTorch import).

    uv run python scripts/export_models.py export                # best seed per architecture
    uv run python scripts/export_models.py export --all-seeds    # all 15 completed M5 runs
    uv run python scripts/export_models.py verify checkpoints/m5  # re-hash every listed file

A bundle holds, per run, ``best.pt`` (weights + preprocessing + provenance; no optimizer state,
unlike ``last.pt``), ``config.json``, ``summary.json`` and ``metrics.jsonl`` without the
per-patient Dice table, plus ``MANIFEST.json`` with the SHA-256 of every file. The app reads a
bundle like ``runs/`` (``BRAINSIGHT_RUNS_DIR``) and refuses a checkpoint whose hash differs from
the manifest. Output goes to git-ignored ``checkpoints/``: never commit or publish it unasked.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from brainsight import experiments

DEFAULT_OUT = experiments.REPO_ROOT / "checkpoints" / "m5"
COPIED = ("best.pt", "config.json", "summary.json")


def select(rows: list[dict], all_seeds: bool) -> list[dict]:
    done = [
        r for r in rows if r["status"] == "completed" and not r["development"] and r["has_best"]
    ]
    if all_seeds:
        return sorted(done, key=lambda r: (r["arch"], r["seed"]))
    best = {}
    for r in done:  # selection by validation patient Dice only (never test data)
        if r["arch"] not in best or r["best_patient_dice"] > best[r["arch"]]["best_patient_dice"]:
            best[r["arch"]] = r
    return [best[a] for a in sorted(best)]


def export(out: Path, all_seeds: bool) -> dict:
    rows = select(experiments.discover_runs(), all_seeds)
    if not rows:
        sys.exit("no completed M5 run with a best.pt below " + str(experiments.runs_root()))
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; remove it or choose another --out")
    files, runs = {}, []
    for r in rows:
        src = Path(r["run_dir"])
        dst = out / src.name
        dst.mkdir(parents=True)
        for name in COPIED:
            shutil.copy2(src / name, dst / name)
        records = experiments.read_metrics(src)
        for rec in records:  # curves only: drop per-patient values (patient IDs as keys)
            (rec.get("validation") or {}).pop("per_patient_dice", None)
        (dst / "metrics.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in records), encoding="utf-8"
        )
        for path in sorted(dst.iterdir()):
            rel = path.relative_to(out).as_posix()
            files[rel] = {"bytes": path.stat().st_size, "sha256": experiments.sha256(path)}
        runs.append(
            {
                "run_dir": src.name,
                "arch": r["arch"],
                "seed": r["seed"],
                "best_epoch": r["best_epoch"],
                "validation_patient_dice": r["best_patient_dice"],
            }
        )
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "selection": "all completed M5 runs"
        if all_seeds
        else "best validation patient Dice seed per architecture",
        "runs": runs,
        "files": files,
    }
    (out / experiments.MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=DEFAULT_OUT)
    e.add_argument("--all-seeds", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("bundle", type=Path, nargs="?", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "export":
        m = export(args.out.resolve(), args.all_seeds)
        size = sum(f["bytes"] for f in m["files"].values()) / 2**20
        print(
            f"exported {len(m['runs'])} runs, {len(m['files'])} files, {size:.1f} MiB to {args.out}"
        )
        for r in m["runs"]:
            print(f"  {r['arch']} seed {r['seed']}  val pDice {r['validation_patient_dice']:.4f}")
    problems = experiments.verify_bundle(
        args.bundle.resolve() if args.command == "verify" else args.out.resolve()
    )
    print("integrity: OK" if not problems else "integrity: FAILED\n  " + "\n  ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
