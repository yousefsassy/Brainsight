"""Verify the 15 M5 main runs and compare A1-A5 on validation (torch-free, saved run files only).

Usage:  uv run python scripts/compare_m5.py [--json docs/evidence/m5_validation_comparison.json]

Per run: completion, checkpoint files, metrics.jsonl continuity (epochs 1..N, best epoch and score
match summary.json), frozen configuration (configs/train/m5_main.toml), split and data, commits.
Per architecture: best-checkpoint validation metrics for seeds 42/43/44, mean and sample SD.
Validation subset only; the test subset is never read.
"""

import argparse
import json
import statistics
import tomllib

from brainsight.experiments import read_metrics, runs_root

SEEDS = (42, 43, 44)
ARCHS = ("A1", "A2", "A3", "A4", "A5")
KEYS = (
    "patient_dice",
    "global_dice",
    "iou",
    "precision",
    "recall",
    "positive_slice_dice",
    "empty_slice_fp_rate",
)


def check_run(run_dir, frozen: dict, identity: dict) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    records = read_metrics(run_dir)
    epochs = [r["epoch"] for r in records]
    best = max(records, key=lambda r: (r["validation"]["patient_dice"], -r["epoch"]))
    tc = config["train_config"]
    problems = []
    if summary["status"] != "completed" or summary.get("error"):
        problems.append(f"status {summary['status']} error {summary.get('error')}")
    for name in ("best.pt", "last.pt"):
        if not (run_dir / name).is_file():
            problems.append(f"missing {name}")
    if epochs != list(range(1, len(epochs) + 1)) or len(epochs) != summary["epochs_completed"]:
        problems.append(f"metrics epochs not 1..{summary['epochs_completed']}")
    if best["epoch"] != summary["best_epoch"] or best["validation"] != summary["best_validation"]:
        problems.append("best epoch/metrics differ between metrics.jsonl and summary.json")
    drift = {k: (tc.get(k), v) for k, v in frozen.items() if tc.get(k) != v}
    if drift:
        problems.append(f"config differs from frozen M5: {drift}")
    if config["data"] != identity:
        problems.append("data fingerprint or split differs from the other runs")
    commits = [line.split()[:3] for line in (run_dir / "git.txt").read_text().splitlines()]
    times = [r["time_s"]["epoch"] for r in records]
    gamma = [r.get("gamma") for r in records]
    row = {
        "experiment": summary["experiment"],
        "run_dir": run_dir.name,
        "arch": tc["arch"],
        "model": config["model_config"],
        "seed": tc["seed"],
        "epochs_completed": summary["epochs_completed"],
        "stop_reason": summary["stop_reason"],
        "best_epoch": summary["best_epoch"],
        "best": {k: best["validation"][k] for k in KEYS},
        "train_time_h": summary["train_time_h"],
        "sum_epoch_time_h": sum(times) / 3600,
        "median_epoch_s": statistics.median(times),
        "gamma_best": gamma[best["epoch"] - 1],
        "gamma_final": gamma[-1],
        "commits": commits,
        "resumed": len(commits) > 1,
        "problems": problems,
    }
    if "classification" in best["validation"]:
        row["best_classification"] = best["validation"]["classification"]
    return row


def stats(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the comparison to this file")
    args = parser.parse_args()
    root = runs_root()
    frozen = tomllib.loads((root.parent / "configs/train/m5_main.toml").read_text(encoding="utf-8"))
    dirs = sorted(d for d in root.glob("*__main__s4[234]") if d.is_dir())
    identity = json.loads((dirs[0] / "config.json").read_text(encoding="utf-8"))["data"]
    runs = [check_run(d, frozen, identity) for d in dirs]
    found = {(r["arch"], r["seed"]) for r in runs}
    missing = [f"{a} s{s}" for a in ARCHS for s in SEEDS if (a, s) not in found]
    assert len(runs) == len(found), "duplicate run directories for one architecture/seed"

    architectures = []
    for arch in ARCHS:
        rows = sorted((r for r in runs if r["arch"] == arch), key=lambda r: r["seed"])
        if not rows:
            continue
        spec = rows[0]["model"]
        architectures.append(
            {
                "arch": arch,
                "name": spec["name"],
                "attention_gates": spec["attention_gates"],
                "transformer": spec["transformer"],
                "classification": spec["classification"],
                "seeds": [r["seed"] for r in rows],
                **{k: stats([r["best"][k] for r in rows]) for k in KEYS},
                "epochs_completed": [r["epochs_completed"] for r in rows],
                "best_epoch": [r["best_epoch"] for r in rows],
                "train_time_h": [r["train_time_h"] for r in rows],
            }
        )
    ranking = sorted(architectures, key=lambda a: -a["patient_dice"]["mean"])
    result = {
        "source": "runs/*__main__s4[234]/{summary,config}.json + metrics.jsonl (validation only)",
        "selection": "best checkpoint = max validation patient macro Dice; sd = sample SD (n-1)",
        "split": identity,
        "runs_found": len(runs),
        "missing": missing,
        "problems": {r["experiment"]: r["problems"] for r in runs if r["problems"]},
        "ranking_by_mean_patient_dice": [a["arch"] for a in ranking],
        "architectures": architectures,
        "runs": runs,
    }
    for r in runs:
        b = r["best"]
        g = r["gamma_final"]
        g = "" if g is None else f" gamma {r['gamma_best']:+.4f}/{g:+.4f}"
        print(
            f"{r['arch']} s{r['seed']} pD {b['patient_dice']:.4f} gD {b['global_dice']:.4f} "
            f"IoU {b['iou']:.4f} P {b['precision']:.4f} R {b['recall']:.4f} "
            f"posD {b['positive_slice_dice']:.4f} eFP {b['empty_slice_fp_rate']:.4f} "
            f"ep {r['epochs_completed']}/best {r['best_epoch']} {r['train_time_h']:.2f}h{g}"
            + (" RESUMED" if r["resumed"] else "")
            + (f" PROBLEMS {r['problems']}" if r["problems"] else "")
        )
    for a in ranking:
        print(
            f"{a['arch']} pDice {a['patient_dice']['mean']:.4f} +- {a['patient_dice']['sd']:.4f}"
            f" | gDice {a['global_dice']['mean']:.4f} +- {a['global_dice']['sd']:.4f}"
        )
    print(f"runs {len(runs)} missing {missing} problems {len(result['problems'])}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
