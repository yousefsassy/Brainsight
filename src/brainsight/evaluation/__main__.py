"""M5 final evaluation CLI (EXPERIMENTAL_PROTOCOL.md §6, §9). Run the steps in this order::

    uv run python -m brainsight.evaluation freeze    # validation only: thresholds, strata, hashes
    git commit configs/eval/m5_test_protocol.json    # committed before any test-set use
    uv run python -m brainsight.evaluation test      # once: refuses a dirty tree or existing output
    uv run python -m brainsight.evaluation probe     # validation/training-only mechanistic probes
    uv run python -m brainsight.evaluation analyze   # aggregates, statistics → docs/evidence

Per-slice records and predicted masks are patient-derived and stay in git-ignored
``data/evaluation/m5/``; committed files hold aggregates without patient identifiers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from brainsight.data.index import SPLIT_PATH, data_dir
from brainsight.experiments import REPO_ROOT, sha256

PROTOCOL = REPO_ROOT / "configs" / "eval" / "m5_test_protocol.json"
EVIDENCE = REPO_ROOT / "docs" / "evidence"
GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 … 0.95 (protocol §4)
BOOTSTRAP = {"draws": 10_000, "seed": 20261213}
DEPLOYMENT_DEFAULT = {"arch": "A2", "seed": 43, "decision": "D-033"}


def out_dir() -> Path:
    return data_dir() / "evaluation" / "m5"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")


def _rel(path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def _device():
    import torch

    from brainsight.reproducibility import environment_report

    if not torch.cuda.is_available():
        sys.exit(
            "CUDA is required: the frozen protocol uses the training validation pass (bf16 "
            "autocast)"
        )
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    return torch.device("cuda"), environment_report()


def _choose_threshold(curve: dict) -> float:
    """Max validation patient Dice; ties → closest to 0.5, then the lower threshold."""
    best = max(curve.values())
    ties = [t for t, v in curve.items() if v == best]
    return min(ties, key=lambda t: (abs(t - 0.5), t))


def freeze(_args) -> None:
    import torch

    from brainsight.data import load_cache
    from brainsight.evaluation.inference import load, select_runs, subset_records
    from brainsight.training.engine import data_identity
    from brainsight.training.metrics import segmentation_metrics

    device, env = _device()
    runs = select_runs()
    arrays = load_cache()
    identity = data_identity(arrays)
    train_pos = arrays["masks"][arrays["subset"] == "train"].reshape(-1, 256 * 256).sum(1)
    train_pos = train_pos[train_pos > 0]
    edges = [float(v) for v in np.percentile(train_pos, [33, 67])]
    records, entries = [], []
    for r in runs:
        run_dir = Path(r["run_dir"])
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config["data"] != identity:
            sys.exit(f"{r['experiment']}: data identity differs from the cache")
        ckpt_path = run_dir / "best.pt"
        model, ckpt, cfg, pre = load(ckpt_path, device)
        df, _, grid = subset_records(model, cfg, pre, arrays, "validation", device, grid=GRID)
        patients = df["patient_id"].tolist()
        curve = {
            t: segmentation_metrics(grid[:, k], patients)["patient_dice"]
            for k, t in enumerate(GRID)
        }
        t2 = _choose_threshold(curve)
        for j, c in enumerate(("tp", "fp", "fn", "tn")):
            df[f"{c}_t2"] = grid[:, GRID.index(t2), j]
        recomputed = segmentation_metrics(df[["tp", "fp", "fn", "tn"]].to_numpy(), patients)[
            "patient_dice"
        ]
        logged = ckpt["metrics"]["patient_dice"]
        if abs(recomputed - logged) > 1e-9 or abs(logged - r["best_patient_dice"]) > 1e-12:
            sys.exit(
                f"{r['experiment']}: validation Dice not reproduced ({recomputed} vs {logged})"
            )
        commits = [line.split()[:3] for line in (run_dir / "git.txt").read_text().splitlines()]
        records.append(df.assign(experiment=r["experiment"], arch=r["arch"], seed=r["seed"]))
        entries.append(
            {
                "experiment": r["experiment"],
                "arch": r["arch"],
                "seed": r["seed"],
                "run_dir": run_dir.name,
                "checkpoint": f"{run_dir.name}/best.pt",
                "sha256": sha256(ckpt_path),
                "bytes": ckpt_path.stat().st_size,
                "best_epoch": ckpt["epoch"],
                "validation_patient_dice_logged": logged,
                "validation_patient_dice_recomputed": recomputed,
                "model_config": ckpt["model_config"],
                "secondary_threshold": t2,
                "validation_threshold_curve": {str(t): v for t, v in curve.items()},
                "git": commits,
                "resumed": len(commits) > 1,
                "dirty_at_start_or_resume": any(c[2] == "dirty=True" for c in commits),
            }
        )
        print(
            f"{r['experiment']}: sha {entries[-1]['sha256'][:12]} "
            f"val pDice {recomputed:.6f} t2 {t2}"
        )
        del model
        torch.cuda.empty_cache()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(records).to_csv(out / "validation_records.csv.gz", index=False)
    a2 = [e for e in entries if e["arch"] == "A2"]
    best_a2 = max(a2, key=lambda e: (e["validation_patient_dice_logged"], -e["seed"]))
    if best_a2["seed"] != DEPLOYMENT_DEFAULT["seed"]:
        sys.exit(f"D-033 default A2 s43 is not the best-validation A2 seed ({best_a2['seed']})")
    protocol = {
        "name": "M5 final test evaluation protocol",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "code_commit_at_freeze": _git("rev-parse", "HEAD"),
        "status": "FROZEN before any test-set inference; changing it requires a decision record",
        "data": {
            **identity,
            "split_path": _rel(SPLIT_PATH),
            "validation_slices": int((arrays["subset"] == "validation").sum()),
            "test_slices": int((arrays["subset"] == "test").sum()),
            "test_patients": int(len(set(arrays["patient_id"][arrays["subset"] == "test"]))),
        },
        "inference": {
            "preprocessing": "checkpoint['preprocess'] (slice_zscore, no augmentation)",
            "precision": "bf16 autocast on CUDA, sigmoid and threshold in float32 (as training "
            "validation)",
            "batch_size": 16,
            "order": "manifest order",
            "cudnn_deterministic": True,
            "environment": env,
        },
        "primary": {
            "metric": "patient macro Dice",
            "threshold": 0.5,
            "checkpoint": "best.pt (validation-selected, D-006)",
        },
        "secondary_threshold": {
            "grid": list(GRID),
            "rule": "per run: max validation patient Dice; ties → closest to 0.5, then lower",
            "use": "applied once to test; reported separately, never replaces threshold 0.5",
        },
        "size_strata": {
            "source": f"training positive slices (n = {len(train_pos)}), annotated area in px",
            "percentiles": [33, 67],
            "edges_px": edges,
            "rule": "small <= p33 < medium <= p67 < large",
        },
        "conventions": {
            "overlap": "both empty → Dice = IoU = precision = recall = 1; empty prediction with "
            "foreground → 0; "
            "FP on empty truth → Dice = IoU = precision = 0, recall = 1 (training definitions)",
            "boundary": "4-neighbour boundary pixels, Euclidean px between pixel centres; HD95 "
            "= max of the two "
            "directed 95th percentiles; ASSD = mean of pooled distances in both directions; "
            "only slices "
            "with both masks non-empty; 'missed' (foreground, empty prediction) and "
            "'false_positive_on_empty' "
            "slices are counted, never dropped silently; per-patient mean, then mean over patients",
            "units": "pixels and % of a 256 × 256 image; no physical units, no volumes",
        },
        "classification": {
            "label": "slice has any annotated foreground",
            "mask_derived_score": "max pixel probability (score > 0.5 ⇔ predicted area > 0 at "
            "threshold 0.5)",
            "head": "A5 sigmoid(cls_logit), threshold 0.5",
            "metrics": "accuracy, precision, recall, specificity, F1, confusion, AUROC (rank), "
            "AUPRC "
            "(step-wise average precision), Brier, ECE (15 equal-width bins), head/mask "
            "disagreement",
        },
        "quantification": "area MAE (px, % of image), signed bias, relative area error on "
        "annotated slices "
        "(undefined slices counted), Pearson r, Bland–Altman on slices with annotated or predicted "
        "foreground (bias ± 1.96 SD), centroid distance in px when both masks are non-empty",
        "statistics": {
            "unit": "test patient (n = 16); per architecture, patient Dice averaged over seeds "
            "42/43/44",
            "contrasts": "A2−A1, A3−A1, A4−A2, A4−A3, A5−A4, interaction (A4−A3)−(A2−A1)",
            "effect": "mean paired difference, 95 % percentile bootstrap CI (patients resampled)",
            "bootstrap": BOOTSTRAP,
            "test": "exact two-sided Wilcoxon signed-rank (zeros dropped, average ranks), "
            "Holm-adjusted over the 6 contrasts",
            "seed_spread": "mean ± sample SD over the 3 seeds for every metric (descriptive)",
            "interpretation": "no superiority claim from p-values alone or from differences "
            "within seed SD",
        },
        "subgroups": {
            "channel_availability": "docs/evidence/m1_dataset_audit.json "
            "channel_equal_to_flair: flair_only = "
            "pre_patients; post_contrast_missing = post_patients − pre_patients; complete = others "
            "(descriptive, exploratory: subgroups are small)",
        },
        "qualitative_examples": {
            "model_per_arch": "seed with the highest validation patient Dice",
            "slices": "from the deployment default's test predictions at 0.5, positive slices "
            "ranked by slice "
            "Dice: the 90th, 50th and 10th percentile slices, the worst positive slice, the "
            "empty slice with "
            "the largest false-positive area, and the positive slice of a FLAIR-only patient "
            "with median "
            "Dice; ties by patient_id, slice_index; at most one slice per patient per category",
        },
        "deployment_default": {
            **DEPLOYMENT_DEFAULT,
            "validation_patient_dice": best_a2["validation_patient_dice_logged"],
        },
        "runs": entries,
    }
    _write(PROTOCOL, protocol)
    print(f"strata edges {edges}; protocol written to {_rel(PROTOCOL)}")


def _check_clean_and_committed() -> dict:
    head = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        sys.exit(f"tracked files differ from HEAD; commit first:\n{dirty}")
    if not _git("ls-files", _rel(PROTOCOL)):
        sys.exit("the frozen protocol is not committed")
    return {"commit": head, "dirty": False}


def test(_args) -> None:
    import torch

    from brainsight.data import load_cache
    from brainsight.evaluation.inference import load, subset_records
    from brainsight.experiments import runs_root
    from brainsight.training.engine import data_identity

    git = _check_clean_and_committed()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    out = out_dir()
    if (out / "test_records.csv.gz").exists():
        sys.exit("test predictions already exist: the test set is evaluated once (protocol §6)")
    device, env = _device()
    arrays = load_cache()
    identity = data_identity(arrays)
    if any(identity[k] != protocol["data"][k] for k in identity):
        sys.exit("dataset or split differs from the frozen protocol")
    started = datetime.now().isoformat(timespec="seconds")
    records, masks, verified = [], {}, []
    for e in protocol["runs"]:
        path = runs_root() / e["checkpoint"]
        digest = sha256(path)
        if digest != e["sha256"]:
            sys.exit(f"{e['experiment']}: checkpoint hash differs from the frozen protocol")
        t0 = time.perf_counter()
        model, ckpt, cfg, pre = load(path, device)
        df, packed, _ = subset_records(
            model,
            cfg,
            pre,
            arrays,
            "test",
            device,
            secondary=e["secondary_threshold"],
            keep_masks=True,
        )
        records.append(df.assign(experiment=e["experiment"], arch=e["arch"], seed=e["seed"]))
        masks[e["experiment"]] = packed
        verified.append(
            {"experiment": e["experiment"], "sha256": digest, "seconds": time.perf_counter() - t0}
        )
        print(f"{e['experiment']}: {len(df)} test slices")
        del model
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(records).to_csv(out / "test_records.csv.gz", index=False)
    np.savez_compressed(out / "test_pred_masks_packed.npz", **masks)
    _write(
        EVIDENCE / "m5_test_provenance.json",
        {
            "evaluation_commit": git["commit"],
            "working_tree_clean": True,
            "protocol": _rel(PROTOCOL),
            "protocol_sha256": sha256(PROTOCOL),
            "started": started,
            "finished": datetime.now().isoformat(timespec="seconds"),
            "data": identity,
            "test_slices": int(sum(len(r) for r in records) / len(records)),
            "runs_evaluated": len(records),
            "checkpoints_verified": verified,
            "environment": env,
            "outputs": "data/evaluation/m5/test_records.csv.gz, test_pred_masks_packed.npz "
            "(git-ignored)",
        },
    )


def probe(_args) -> None:
    import torch

    from brainsight.data import LGGSliceDataset, load_cache
    from brainsight.evaluation import probes
    from brainsight.evaluation.inference import load
    from brainsight.experiments import runs_root
    from brainsight.models import count_parameters

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    device, env = _device()
    arrays = load_cache()
    result = {
        "source": "validation slices (and training slices for gradients); never test",
        "runs": {},
        "latency": {},
    }
    for e in protocol["runs"]:
        spec = e["model_config"]
        if not (spec["transformer"] or spec["attention_gates"]):
            continue
        model, _, cfg, pre = load(runs_root() / e["checkpoint"], device)
        entry = {}
        if spec["transformer"]:
            entry["transformer"] = probes.transformer_contribution(model, cfg, pre, arrays, device)
        if spec["attention_gates"]:
            entry["attention"] = probes.attention_localization(model, cfg, pre, arrays, device)
        if spec["classification"]:
            entry["gradient_conflict"] = probes.gradient_conflict(model, cfg, pre, arrays, device)
        result["runs"][e["experiment"]] = entry
        print(e["experiment"], json.dumps(entry.get("transformer", {}).get("ablation_delta")))
        del model
        torch.cuda.empty_cache()
    for arch in ("A1", "A2", "A3", "A4", "A5"):
        e = max(
            (r for r in protocol["runs"] if r["arch"] == arch),
            key=lambda r: r["validation_patient_dice_logged"],
        )
        model, _, cfg, pre = load(runs_root() / e["checkpoint"], "cpu")
        x = LGGSliceDataset(arrays, "validation", pre)[0]["image"][None]  # one real slice
        result["latency"][arch] = {
            "parameters": count_parameters(model),
            "gpu_ms_median": probes.latency(model, cfg, x, device),
            "cpu_ms_median": probes.latency(model, cfg, x, torch.device("cpu")),
            "cpu_threads": torch.get_num_threads(),
            "runs": 100,
            "warmup": 10,
        }
        print(arch, result["latency"][arch])
        del model
        torch.cuda.empty_cache()
    result["environment"] = env
    result["code_commit"] = _git("rev-parse", "HEAD")
    result["working_tree_clean"] = not _git("status", "--porcelain", "--untracked-files=no")
    _write(EVIDENCE / "m5_probes.json", result)


def analyze(_args) -> None:
    from brainsight.evaluation import analysis

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    out = out_dir()
    edges = protocol["size_strata"]["edges_px"]
    runs = protocol["runs"]
    audit = json.loads((EVIDENCE / "m1_dataset_audit.json").read_text(encoding="utf-8"))[
        "channel_equal_to_flair"
    ]
    result = {
        "protocol": _rel(PROTOCOL),
        "protocol_sha256": sha256(PROTOCOL),
        "analysis_commit": _git("rev-parse", "HEAD"),
        "provenance": json.loads(
            (EVIDENCE / "m5_test_provenance.json").read_text(encoding="utf-8")
        ),
        "deployment_default": protocol["deployment_default"],
        "secondary_thresholds": {e["experiment"]: e["secondary_threshold"] for e in runs},
        "subsets": {},
    }
    private = {}
    for subset in ("validation", "test"):
        records = pd.read_csv(out / f"{subset}_records.csv.gz")
        metrics = analysis.per_run(records, edges)
        summary = analysis.across_seeds(metrics, runs)
        table = analysis.patient_table(records, runs)
        arch_table = analysis.seed_averaged(table, runs)
        arch_t2 = analysis.seed_averaged(analysis.patient_table(records, runs, "_t2"), runs)
        groups, group = analysis.channel_groups(arch_table, audit)
        result["subsets"][subset] = {
            "slices": int(len(records) / len(runs)),
            "patients": int(records["patient_id"].nunique()),
            "per_run": metrics,
            "per_arch": summary,
            "ranking_by_mean_patient_dice": analysis.ranking(summary),
            "seed_averaged_patient_dice": {
                a: analysis.mean_sd(arch_table[a]) for a in analysis.ARCHS
            },
            "patient_dice_distribution": {
                a: sorted(arch_table[a].round(4).tolist()) for a in analysis.ARCHS
            },
            "contrasts": analysis.contrasts(arch_table, **BOOTSTRAP),
            "contrasts_secondary_threshold": analysis.contrasts(arch_t2, **BOOTSTRAP),
            "channel_groups": groups,
            "failure_cases": analysis.failure_cases(records, arch_table, group),
        }
        private[subset] = table.join(arch_table.add_prefix("mean_")).assign(
            channel_group=pd.Series(group)
        )
        print(subset, "ranking", result["subsets"][subset]["ranking_by_mean_patient_dice"])
        for c in result["subsets"][subset]["contrasts"]:
            print(
                f"  {c['contrast']}: {c['mean_difference']:+.4f} "
                f"CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] "
                f"p {c['wilcoxon']['p']:.4f} holm {c['wilcoxon']['p_holm']:.4f}"
            )
    probes_path = EVIDENCE / "m5_probes.json"
    if probes_path.exists():
        result["probes"] = json.loads(probes_path.read_text(encoding="utf-8"))
    _write(EVIDENCE / "m5_final_evaluation.json", result)
    for subset, table in private.items():
        table.to_csv(out / f"{subset}_per_patient.csv")  # identifiers: git-ignored only
    print(f"wrote {_rel(EVIDENCE / 'm5_final_evaluation.json')}; private per-patient tables: {out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m brainsight.evaluation", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("test", test), ("probe", probe), ("analyze", analyze)):
        sub.add_parser(name).set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
