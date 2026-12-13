"""Aggregate saved per-slice records into the final comparison (no model, no GPU).

Unit of inference: the patient. Per architecture, a patient's Dice is averaged over the three
seeds before any paired comparison; seed spread is reported separately as mean ± sample SD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brainsight.evaluation.metrics import per_patient, run_metrics
from brainsight.evaluation.stats import holm, mean_sd, paired_contrast

ARCHS = ("A1", "A2", "A3", "A4", "A5")

# Planned contrasts (fixed before test inference): weights on seed-averaged patient Dice.
CONTRASTS = {
    "attention: A2 - A1": {"A2": 1, "A1": -1},
    "transformer: A3 - A1": {"A3": 1, "A1": -1},
    "transformer given attention: A4 - A2": {"A4": 1, "A2": -1},
    "attention given transformer: A4 - A3": {"A4": 1, "A3": -1},
    "auxiliary classification: A5 - A4": {"A5": 1, "A4": -1},
    "interaction: (A4 - A3) - (A2 - A1)": {"A4": 1, "A3": -1, "A2": -1, "A1": 1},
}


def flatten(d: dict, prefix: str = "") -> dict:
    """Numeric leaves of a nested dict as ``{"a.b.c": value}`` (lists and strings skipped)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def per_run(records: pd.DataFrame, edges) -> dict:
    """``{experiment: run_metrics}`` for every run in a subset's records."""
    return {e: run_metrics(g, edges) for e, g in records.groupby("experiment", sort=False)}


def across_seeds(metrics: dict, runs: list[dict]) -> dict:
    """Per architecture: mean, sample SD and the per-seed values of every numeric metric."""
    out = {}
    for arch in ARCHS:
        rows = sorted((r for r in runs if r["arch"] == arch), key=lambda r: r["seed"])
        flat = [flatten(metrics[r["experiment"]]) for r in rows]
        keys = [k for k in flat[0] if all(k in f and np.isfinite(f[k]) for f in flat)]
        out[arch] = {
            "seeds": [r["seed"] for r in rows],
            "metrics": {
                k: {**mean_sd([f[k] for f in flat]), "values": [f[k] for f in flat]} for k in keys
            },
        }
    return out


def patient_table(records: pd.DataFrame, runs: list[dict], suffix: str = "") -> pd.DataFrame:
    """Patients × experiments of patient Dice (pooled counts per patient)."""
    cols = {
        r["experiment"]: per_patient(records[records["experiment"] == r["experiment"]], suffix)[
            "dice"
        ]
        for r in runs
    }
    return pd.DataFrame(cols)


def seed_averaged(table: pd.DataFrame, runs: list[dict]) -> pd.DataFrame:
    """Patients × architectures: patient Dice averaged over the three seeds."""
    return pd.DataFrame(
        {a: table[[r["experiment"] for r in runs if r["arch"] == a]].mean(1) for a in ARCHS}
    )


def contrasts(arch_table: pd.DataFrame, draws: int, seed: int) -> list[dict]:
    """The planned paired contrasts with bootstrap CI, exact Wilcoxon and Holm adjustment."""
    out = []
    for name, weights in CONTRASTS.items():
        diff = sum(w * arch_table[a] for a, w in weights.items())
        out.append(
            {"contrast": name, "weights": weights, **paired_contrast(diff.to_numpy(), draws, seed)}
        )
    adjusted = holm([c["wilcoxon"]["p"] for c in out])
    for c, p in zip(out, adjusted, strict=True):
        c["wilcoxon"]["p_holm"] = p
    return out


def channel_groups(arch_table: pd.DataFrame, audit: dict) -> tuple[dict, dict]:
    """Descriptive patient Dice by MRI channel availability (M1 audit lists; small subgroups)."""
    flair_only = set(audit["pre_patients"])  # pre == FLAIR on all slices; post too (M1)
    post_missing = set(audit["post_patients"]) - flair_only
    group = {
        p: "flair_only"
        if p in flair_only
        else "post_contrast_missing"
        if p in post_missing
        else "complete"
        for p in arch_table.index
    }
    out = {}
    for name in ("complete", "post_contrast_missing", "flair_only"):
        rows = arch_table[[group[p] == name for p in arch_table.index]]
        out[name] = {
            "patients": len(rows),
            "patient_dice_mean": {a: float(rows[a].mean()) if len(rows) else None for a in ARCHS},
            "patient_dice_values": {a: rows[a].round(4).tolist() for a in ARCHS}
            if len(rows) <= 3
            else None,
        }
    return out, group


def failure_cases(records: pd.DataFrame, arch_table: pd.DataFrame, group: dict, k: int = 3) -> dict:
    """Worst patients by Dice averaged over all architectures, described without identifiers."""
    overall = arch_table.mean(1).sort_values()
    first = records[records["experiment"] == records["experiment"].iloc[0]]
    stats = first.groupby("patient_id").agg(
        slices=("truth_area", "size"),
        positive_slices=("truth_area", lambda a: int((a > 0).sum())),
        annotated_px_total=("truth_area", "sum"),
        annotated_px_median_positive=(
            "truth_area",
            lambda a: float(a[a > 0].median()) if (a > 0).any() else 0.0,
        ),
    )
    missed = (
        records[records["status"] == "missed"].groupby("patient_id").size()
        / records["experiment"].nunique()
    )
    worst = []
    for rank, pid in enumerate(overall.index[:k], 1):
        worst.append(
            {
                "rank": rank,
                "patient_dice_by_arch": {a: round(float(arch_table.loc[pid, a]), 4) for a in ARCHS},
                "channel_group": group[pid],
                **{
                    c: (int(v) if c != "annotated_px_median_positive" else float(v))
                    for c, v in stats.loc[pid].items()
                },
                "missed_slices_per_run_mean": float(missed.get(pid, 0.0)),
            }
        )
    return {
        "worst_patients": worst,
        "patients_below_0_5_any_arch": int((arch_table.min(1) < 0.5).sum()),
        "missed_slices_total_all_runs": int((records["status"] == "missed").sum()),
        "false_positive_empty_slices_total_all_runs": int(
            (records["status"] == "false_positive_on_empty").sum()
        ),
    }


def ranking(summary: dict) -> list[str]:
    return sorted(ARCHS, key=lambda a: -summary[a]["metrics"]["overlap.patient_dice"]["mean"])
