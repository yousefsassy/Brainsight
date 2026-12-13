"""Training CLI.

uv run python -m brainsight.training run --config configs/train/m5_main.toml --arch A1 --seed 42
uv run python -m brainsight.training queue configs/queue/m5_main.toml
uv run python -m brainsight.training status
"""

from __future__ import annotations

import argparse
import tomllib
from datetime import datetime

from brainsight.training.engine import TrainConfig, runs_dir, train
from brainsight.training.queue import print_status, run_queue


def _value(text: str):
    """TOML scalar if it parses (``42``, ``1e-4``, ``true``), else the raw string (``unit``)."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m brainsight.training")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="train one experiment")
    run.add_argument("--config", help="TOML training config (flat keys)")
    run.add_argument("--arch")
    run.add_argument("--seed", type=int)
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    run.add_argument("--run-dir", help="default: <runs>/<timestamp>_<experiment>")
    run.add_argument("--resume", action="store_true", help="continue from run-dir/last.pt")
    run.add_argument("--stop-file", help="save and stop after the epoch in which this file exists")
    queue = sub.add_parser("queue", help="run a queue file sequentially")
    queue.add_argument("queue_file")
    queue.add_argument("--retry-failed", action="store_true")
    sub.add_parser("status", help="show queue and current-run progress")
    args = parser.parse_args(argv)

    if args.command == "queue":
        run_queue(args.queue_file, args.retry_failed)
    elif args.command == "status":
        print_status()
    else:
        overrides = dict(item.split("=", 1) for item in args.set)
        overrides = {k.strip(): _value(v.strip()) for k, v in overrides.items()}
        overrides |= {k: v for k, v in (("arch", args.arch), ("seed", args.seed)) if v is not None}
        cfg = TrainConfig.load(args.config, **overrides)
        run_dir = (
            args.run_dir or runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.experiment_name}"
        )
        print(f"run {cfg.experiment_name} -> {run_dir}", flush=True)
        summary = train(
            cfg,
            run_dir,
            resume=args.resume,
            stop_file=args.stop_file,
            log=lambda m: print(m, flush=True),
        )
        print(
            f"{summary['status']} ({summary['stop_reason']}): best patient Dice "
            f"{summary['best_patient_dice']} at epoch {summary['best_epoch']}",
            flush=True,
        )


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this module
    main()
