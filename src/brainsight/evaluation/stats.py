"""Paired patient-level statistics (EXPERIMENTAL_PROTOCOL.md §5.3, §9): NumPy only.

Unit of analysis: one value per patient (patient Dice averaged over the three seeds). Seeds and
slices are never treated as independent observations.
"""

from __future__ import annotations

import numpy as np


def mean_sd(values) -> dict:
    """Mean and sample SD (n − 1); SD is None for a single value."""
    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
        "n": len(v),
    }


def bootstrap_ci(values, draws: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple:
    """Percentile CI of the mean, resampling the units (patients) with replacement."""
    v = np.asarray(values, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(draws, len(v)))
    means = v[idx].mean(1)
    alpha = (1 - level) / 2 * 100
    return float(np.percentile(means, alpha)), float(np.percentile(means, 100 - alpha))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):  # ties share their average rank
        tie = x == value
        ranks[tie] = ranks[tie].mean()
    return ranks


def wilcoxon_signed_rank(diffs, max_exact: int = 18) -> dict:
    """Exact two-sided Wilcoxon signed-rank test by enumerating all 2ⁿ sign patterns.

    Zero differences are dropped (Wilcoxon's method); tied |d| get average ranks, and the exact
    null is computed on those ranks, so ties are handled correctly.
    """
    d = np.asarray(diffs, dtype=np.float64)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p": 1.0}
    if n > max_exact:
        raise ValueError(f"exact enumeration limited to n <= {max_exact}, got {n}")
    ranks = _average_ranks(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    signs = (np.arange(2**n)[:, None] >> np.arange(n)) & 1  # every subset of positive signs
    null = signs @ ranks
    centre = ranks.sum() / 2
    p = float(np.mean(np.abs(null - centre) >= abs(w_plus - centre) - 1e-9))
    return {"n": n, "w_plus": w_plus, "p": min(p, 1.0)}


def holm(pvalues) -> list[float]:
    """Holm–Bonferroni adjusted p-values (family-wise error), in the input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted.tolist()


def paired_contrast(diffs, draws: int = 10_000, seed: int = 0) -> dict:
    """Effect size, bootstrap CI and exact Wilcoxon for per-patient differences (or contrasts)."""
    d = np.asarray(diffs, dtype=np.float64)
    lo, hi = bootstrap_ci(d, draws, seed)
    return {
        "mean_difference": float(d.mean()),
        "median_difference": float(np.median(d)),
        "ci95": [lo, hi],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "patients_higher": int((d > 0).sum()),
        "patients_lower": int((d < 0).sum()),
        "patients_equal": int((d == 0).sum()),
        "wilcoxon": wilcoxon_signed_rank(d),
        "n_patients": len(d),
    }
