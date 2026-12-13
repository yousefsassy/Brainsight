"""Summarize run directories (validation only) from their saved metrics.jsonl.

Usage:  uv run python scripts/summarize_runs.py "*__p?__s41" [--json docs/evidence/m4_pilots.json]

Per run: best epoch by validation patient macro-Dice and that epoch's metrics, the last epoch, the
mean of the last three epochs (stability), the patient-Dice curve, and the Dice of the validation
patients Deliverable 2 missed (docs/evidence/m1_dataset_audit.json).
"""

import argparse
import json
import statistics

from brainsight.data import index
from brainsight.training import read_metrics, runs_dir

KEYS = [
    "patient_dice",
    "global_dice",
    "positive_slice_dice",
    "empty_slice_fp_rate",
    "recall",
    "precision",
    "iou",
]


def summarize(run_dir, missed: list[str]) -> dict:
    records = read_metrics(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = max(records, key=lambda r: (r["validation"]["patient_dice"], -r["epoch"]))
    last = records[-1]

    def pick(record):
        val = record["validation"]
        return {
            "epoch": record["epoch"],
            **{k: round(val[k], 4) for k in KEYS},
            "missed_patients_dice": {p: round(val["per_patient_dice"][p], 4) for p in missed},
        }

    curve = [round(r["validation"]["patient_dice"], 4) for r in records]
    return {
        "experiment": config["experiment"],
        "run_dir": run_dir.name,
        "normalization": config["train_config"]["normalization"],
        "dice_mode": config["train_config"]["dice_mode"],
        "epochs": len(records),
        "best": pick(best),
        "last": pick(last),
        "mean_last3_patient_dice": round(statistics.mean(curve[-3:]), 4),
        "patient_dice_curve": curve,
        "median_epoch_s": round(statistics.median(r["time_s"]["epoch"] for r in records), 1),
        "git": (run_dir / "git.txt").read_text(encoding="utf-8").strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pattern", help="glob for run directory names, e.g. '*__p?__s41'")
    parser.add_argument("--json", help="write the summary to this file")
    args = parser.parse_args()
    audit = index.REPO_ROOT / "docs" / "evidence" / "m1_dataset_audit.json"
    missed = sorted(json.loads(audit.read_text(encoding="utf-8"))["missed_validation_patients"])
    runs = [summarize(d, missed) for d in sorted(runs_dir().glob(args.pattern)) if d.is_dir()]
    result = {"source": "runs/*/metrics.jsonl (validation only)", "missed": missed, "runs": runs}
    for r in runs:
        b, last = r["best"], r["last"]
        print(
            f"{r['experiment']:<24} best pDice {b['patient_dice']:.4f}@{b['epoch']:<3} "
            f"last {last['patient_dice']:.4f} last3 {r['mean_last3_patient_dice']:.4f} | "
            f"gDice {b['global_dice']:.4f} posDice {b['positive_slice_dice']:.4f} "
            f"emptyFP {b['empty_slice_fp_rate']:.4f} recall {b['recall']:.4f} | missed "
            + " ".join(f"{v:.3f}" for v in b["missed_patients_dice"].values())
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
