"""Reload ``best.pt`` of run directories, re-run validation, and compare with the logged score.

Usage:  uv run python scripts/verify_checkpoint.py RUN_DIR [RUN_DIR ...] [--json PATH]

Checks that a checkpoint rebuilds its model from the saved config alone and reproduces the
validation patient macro-Dice recorded at its epoch (validation subset only; never the test subset).
"""

import argparse
import json
from pathlib import Path

import torch

from brainsight.data import LGGSliceDataset, PreprocessConfig, build_loaders, load_cache
from brainsight.training import TrainConfig, evaluate, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--json", help="write the results to this file")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays, results = load_cache(), []
    for run_dir in args.run_dirs:
        model, ckpt = load_checkpoint(run_dir / "best.pt", device)
        cfg = TrainConfig.from_dict(ckpt["train_config"])
        ds = LGGSliceDataset(arrays, "validation", PreprocessConfig(**ckpt["preprocess"]))
        loader = build_loaders({"validation": ds}, cfg.batch_size)["validation"]
        metrics = evaluate(model, loader, cfg, device)
        logged = ckpt["metrics"]["patient_dice"]
        results.append(
            {
                "run": run_dir.name,
                "arch": cfg.arch,
                "epoch": ckpt["epoch"],
                "logged_patient_dice": logged,
                "recomputed_patient_dice": metrics["patient_dice"],
                "abs_diff": abs(metrics["patient_dice"] - logged),
                "git": ckpt["git"],
            }
        )
        print(f"{run_dir.name}: logged {logged:.6f} recomputed {metrics['patient_dice']:.6f}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
