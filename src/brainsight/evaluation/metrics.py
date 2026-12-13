"""Final-evaluation metrics (EXPERIMENTAL_PROTOCOL.md §5 and §9): per-slice records → aggregates.

Pure NumPy/pandas on saved per-slice records, so the analysis and the notebook never rerun a model.
Distances are in pixels (no physical spacing exists). Undefined values are NaN and always counted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brainsight.quantification.measures import boundary
from brainsight.training.metrics import auroc, classification_metrics, segmentation_metrics

IMAGE_PIXELS = 256 * 256
COUNTS = ("tp", "fp", "fn", "tn")


def _min_distances(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """For each point of ``a`` (N, 2), the Euclidean distance to the nearest point of ``b``."""
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        d2 = ((a[i : i + chunk, None, :] - b[None, :, :]) ** 2).sum(-1)
        out[i : i + chunk] = np.sqrt(d2.min(1))
    return out


def surface_distances(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """``(HD95, ASSD)`` in px between the 4-neighbour boundaries of two non-empty 2-D masks.

    HD95 = max of the two directed 95th percentiles; ASSD = mean of all boundary-to-boundary
    distances pooled over both directions (Heimann et al., 2009). NaN if either mask is empty.
    """
    a = np.argwhere(boundary(pred)).astype(np.float64)
    b = np.argwhere(boundary(truth)).astype(np.float64)
    if not len(a) or not len(b):
        return float("nan"), float("nan")
    ab, ba = _min_distances(a, b), _min_distances(b, a)
    hd95 = max(np.percentile(ab, 95), np.percentile(ba, 95))
    return float(hd95), float(np.concatenate([ab, ba]).mean())


def boundary_status(pred_area: int, truth_area: int) -> str:
    """Why a slice has (or lacks) boundary distances: only ``defined`` slices enter averages."""
    if truth_area and pred_area:
        return "defined"
    if truth_area:
        return "missed"  # foreground annotated, nothing predicted: counted, never silently dropped
    return "false_positive_on_empty" if pred_area else "both_empty"


def _counts(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum())
    fp, fn = int(pred.sum()) - tp, int(truth.sum()) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": pred.size - tp - fp - fn}


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else (float("nan"), float("nan"))


def slice_record(
    prob: np.ndarray, truth: np.ndarray, secondary: float | None = None, threshold: float = 0.5
) -> dict:
    """Everything the analysis needs from one slice: counts at the primary threshold (and the
    secondary one), areas, centroids, boundary distances, and the continuous mask score."""
    truth = truth > 0
    pred = prob > threshold  # same rule as training (sigmoid > 0.5)
    rec = _counts(pred, truth)
    rec["truth_area"], rec["pred_area"] = int(truth.sum()), int(pred.sum())
    rec["status"] = boundary_status(rec["pred_area"], rec["truth_area"])
    rec["hd95"], rec["assd"] = (
        surface_distances(pred, truth) if rec["status"] == "defined" else (np.nan, np.nan)
    )
    rec["truth_cx"], rec["truth_cy"] = _centroid(truth)
    rec["pred_cx"], rec["pred_cy"] = _centroid(pred)
    rec["max_prob"] = float(prob.max())  # mask-derived presence score: > 0.5 ⇔ predicted area > 0
    if secondary is not None:
        rec.update({f"{k}_t2": v for k, v in _counts(prob > secondary, truth).items()})
    return rec


# ---------------------------------------------------------------- aggregation of one run/subset


def overlap_metrics(df: pd.DataFrame, suffix: str = "") -> dict:
    """§5.1 metrics with the training definitions (``segmentation_metrics``)."""
    counts = df[[c + suffix for c in COUNTS]].to_numpy()
    return segmentation_metrics(counts, df["patient_id"].tolist())


def boundary_metrics(df: pd.DataFrame) -> dict:
    """§5.2: per-patient mean over defined slices, then mean over patients; failures counted."""
    status = df["status"].value_counts().to_dict()
    defined = df[df["status"] == "defined"]
    per_patient = defined.groupby("patient_id")[["hd95", "assd"]].mean()
    patients_with_fg = df.loc[df["truth_area"] > 0, "patient_id"].nunique()
    return {
        "hd95_px": float(per_patient["hd95"].mean()) if len(per_patient) else float("nan"),
        "assd_px": float(per_patient["assd"].mean()) if len(per_patient) else float("nan"),
        "hd95_px_slice_median": float(defined["hd95"].median()) if len(defined) else float("nan"),
        "defined_slices": int(status.get("defined", 0)),
        "missed_slices": int(status.get("missed", 0)),
        "false_positive_on_empty_slices": int(status.get("false_positive_on_empty", 0)),
        "both_empty_slices": int(status.get("both_empty", 0)),
        "patients_with_distances": len(per_patient),
        "patients_with_foreground": int(patients_with_fg),
    }


def stratum(area: np.ndarray, edges: tuple[float, float]) -> np.ndarray:
    """small ≤ p33 < medium ≤ p67 < large (training-set percentiles); empty slices get ''."""
    area = np.asarray(area)
    labels = np.where(area <= edges[0], "small", np.where(area <= edges[1], "medium", "large"))
    return np.where(area > 0, labels, "")


def size_strata(df: pd.DataFrame, edges: tuple[float, float]) -> dict:
    """§5.4 per stratum of positive slices: slice Dice, detection (TP > 0) and missed (empty)."""
    pos = df[df["truth_area"] > 0].assign(stratum=lambda d: stratum(d["truth_area"], edges))
    pos = pos.assign(dice=2 * pos["tp"] / (2 * pos["tp"] + pos["fp"] + pos["fn"]))
    out = {}
    for name in ("small", "medium", "large"):
        s = pos[pos["stratum"] == name]
        out[name] = {
            "slices": len(s),
            "patients": int(s["patient_id"].nunique()),
            "positive_slice_dice": float(s["dice"].mean()) if len(s) else float("nan"),
            "detection_rate": float((s["tp"] > 0).mean()) if len(s) else float("nan"),
            "missed_rate": float((s["pred_area"] == 0).mean()) if len(s) else float("nan"),
        }
    return out


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the precision–recall curve as step-wise average precision (ties grouped)."""
    labels = np.asarray(labels).astype(bool)
    if not labels.any():
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    s, y = np.asarray(scores, dtype=np.float64)[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # end index of each distinct score
    tp = np.cumsum(y)[last]
    precision, recall = tp / (last + 1), tp / labels.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def calibration(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict:
    """Brier score and ECE (equal-width bins on [0, 1], weighted |frequency − mean probability|)."""
    probs, labels = np.asarray(probs, dtype=np.float64), np.asarray(labels).astype(float)
    idx = np.minimum((probs * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            conf, freq = probs[sel].mean(), labels[sel].mean()
            ece += sel.mean() * abs(freq - conf)
            table.append({"bin": b, "n": int(sel.sum()), "mean_prob": conf, "frequency": freq})
    return {"brier": float(((probs - labels) ** 2).mean()), "ece": float(ece), "bins": table}


def presence_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    """§5.5 slice-presence metrics plus AUPRC (``classification_metrics`` gives the rest)."""
    out = classification_metrics(scores, labels, threshold)
    out["auprc"] = average_precision(scores, labels)
    out["prevalence"] = float(np.mean(labels))
    return out


def classification_analysis(df: pd.DataFrame) -> dict:
    """Mask-derived presence (max probability; > 0.5 ⇔ area > 0) and, for A5, the head."""
    labels = (df["truth_area"] > 0).to_numpy()
    out = {"mask_derived": presence_metrics(df["max_prob"].to_numpy(), labels)}
    if "cls_prob" in df and df["cls_prob"].notna().all():
        head = df["cls_prob"].to_numpy()
        out["head"] = presence_metrics(head, labels)
        out["head"].update(calibration(head, labels))
        cls_pos, seg_pos = head > 0.5, (df["pred_area"] > 0).to_numpy()
        out["disagreement"] = {
            "rate": float((cls_pos != seg_pos).mean()),
            "head_positive_mask_empty": int((cls_pos & ~seg_pos).sum()),
            "head_negative_mask_present": int((~cls_pos & seg_pos).sum()),
            "slices": len(df),
        }
    return out


def quantification(df: pd.DataFrame) -> dict:
    """§5.6 predicted vs annotated area (px², % of image) and centroid distance in px."""
    pred, truth = df["pred_area"].to_numpy(float), df["truth_area"].to_numpy(float)
    diff = pred - truth
    pos = truth > 0
    rel = diff[pos] / truth[pos]
    either = (pred > 0) | pos
    ba = diff[either]
    cdist = np.hypot(df["pred_cx"] - df["truth_cx"], df["pred_cy"] - df["truth_cy"]).dropna()
    return {
        "area_mae_px": float(np.abs(diff).mean()),
        "coverage_mae_percent": float(np.abs(diff).mean() / IMAGE_PIXELS * 100),
        "area_bias_px": float(diff.mean()),
        "relative_area_error_mean": float(rel.mean()) if pos.any() else float("nan"),
        "relative_area_error_median": float(np.median(rel)) if pos.any() else float("nan"),
        "abs_relative_area_error_mean": float(np.abs(rel).mean()) if pos.any() else float("nan"),
        "relative_error_undefined_slices": int((~pos).sum()),  # annotated area 0
        "pearson_r_positive": float(np.corrcoef(pred[pos], truth[pos])[0, 1])
        if pos.sum() > 1 and pred[pos].std() > 0 and truth[pos].std() > 0
        else float("nan"),
        "bland_altman": {
            "slices": int(either.sum()),  # annotated or predicted foreground
            "bias_px": float(ba.mean()) if len(ba) else float("nan"),
            "sd_px": float(ba.std(ddof=1)) if len(ba) > 1 else float("nan"),
            "loa_low_px": float(ba.mean() - 1.96 * ba.std(ddof=1)) if len(ba) > 1 else float("nan"),
            "loa_high_px": float(ba.mean() + 1.96 * ba.std(ddof=1))
            if len(ba) > 1
            else float("nan"),
        },
        "centroid_distance_px_mean": float(cdist.mean()) if len(cdist) else float("nan"),
        "centroid_distance_px_median": float(cdist.median()) if len(cdist) else float("nan"),
        "centroid_defined_slices": len(cdist),
    }


def per_patient(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Patient Dice from pooled counts (the unit of statistical analysis) plus context columns."""
    cols = [c + suffix for c in COUNTS]
    g = df.groupby("patient_id")
    sums = g[cols].sum()
    tp, fp, fn = (sums[c + suffix] for c in ("tp", "fp", "fn"))
    den = 2 * tp + fp + fn
    return pd.DataFrame(
        {
            "dice": np.where(den > 0, 2 * tp / den.where(den > 0, 1), 1.0),
            "slices": g.size(),
            "positive_slices": g["truth_area"].apply(lambda a: int((a > 0).sum())),
            "truth_area": g["truth_area"].sum(),
        }
    )


def run_metrics(df: pd.DataFrame, edges: tuple[float, float], secondary: bool = True) -> dict:
    """All §5 metrics of one run on one subset (records of a single checkpoint)."""
    overlap = overlap_metrics(df)
    overlap.pop("per_patient_dice")
    out = {
        "overlap": overlap,
        "boundary": boundary_metrics(df),
        "size_strata": size_strata(df, edges),
        "classification": classification_analysis(df),
        "quantification": quantification(df),
    }
    if secondary and "tp_t2" in df:
        t2 = overlap_metrics(df, "_t2")
        t2.pop("per_patient_dice")
        out["overlap_secondary_threshold"] = t2
    return out


__all__ = [
    "auroc",
    "average_precision",
    "boundary_metrics",
    "boundary_status",
    "calibration",
    "classification_analysis",
    "overlap_metrics",
    "per_patient",
    "presence_metrics",
    "quantification",
    "run_metrics",
    "size_strata",
    "slice_record",
    "stratum",
    "surface_distances",
]
