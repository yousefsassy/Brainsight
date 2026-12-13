"""Final-evaluation metrics, statistics, empty-mask conventions and serialization (CPU, no data)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from brainsight.evaluation import analysis, metrics, stats
from brainsight.evaluation.__main__ import _choose_threshold
from brainsight.training.metrics import segmentation_metrics


def square(r0, c0, n, size=32):
    m = np.zeros((size, size), bool)
    m[r0 : r0 + n, c0 : c0 + n] = True
    return m


# ------------------------------------------------------------------ boundary distances


def test_surface_distances_identical_and_known_values():
    assert metrics.surface_distances(square(4, 4, 6), square(4, 4, 6)) == (0.0, 0.0)
    a = np.zeros((8, 8), bool)
    a[0, 0] = True
    b = np.zeros((8, 8), bool)
    b[0, 0:3] = True
    hd95, assd = metrics.surface_distances(a, b)
    # A→B: [0]; B→A: [0, 1, 2] → max(P95) = 1.9; pooled mean = 3 / 4
    assert hd95 == pytest.approx(1.9)
    assert assd == pytest.approx(0.75)
    one = np.zeros((16, 16), bool)
    one[2, 2] = True
    other = np.zeros((16, 16), bool)
    other[5, 6] = True
    assert metrics.surface_distances(one, other) == pytest.approx((5.0, 5.0))


def test_surface_distances_undefined_for_empty_masks():
    empty = np.zeros((8, 8), bool)
    assert all(math.isnan(v) for v in metrics.surface_distances(empty, square(1, 1, 3, 8)))


def test_boundary_status_counts_every_case():
    assert metrics.boundary_status(5, 7) == "defined"
    assert metrics.boundary_status(0, 7) == "missed"
    assert metrics.boundary_status(5, 0) == "false_positive_on_empty"
    assert metrics.boundary_status(0, 0) == "both_empty"


# ------------------------------------------------------------------ per-slice records


def prob_from(mask, high=0.9, low=0.1):
    return np.where(mask, high, low).astype(np.float32)


def test_slice_record_empty_conventions_and_secondary_counts():
    empty = np.zeros((32, 32), bool)
    both = metrics.slice_record(prob_from(empty), empty, secondary=0.05)
    assert both["status"] == "both_empty" and math.isnan(both["hd95"])
    assert both["tp_t2"] == 0 and both["fp_t2"] == 32 * 32  # 0.1 > 0.05 everywhere
    missed = metrics.slice_record(prob_from(empty), square(2, 2, 4))
    assert missed["status"] == "missed" and missed["fn"] == 16 and math.isnan(missed["assd"])
    assert math.isnan(missed["pred_cx"]) and missed["truth_cx"] == pytest.approx(3.5)
    fp = metrics.slice_record(prob_from(square(2, 2, 4)), empty)
    assert fp["status"] == "false_positive_on_empty" and fp["fp"] == 16
    hit = metrics.slice_record(prob_from(square(2, 2, 4)), square(2, 2, 4))
    assert (
        hit["status"] == "defined" and hit["hd95"] == 0.0 and hit["max_prob"] == pytest.approx(0.9)
    )
    assert sum(hit[k] for k in metrics.COUNTS) == 32 * 32


def test_threshold_is_strictly_greater_than():
    prob = np.full((4, 4), 0.5, np.float32)
    rec = metrics.slice_record(prob, np.ones((4, 4), bool))
    assert rec["pred_area"] == 0  # sigmoid(x) > 0.5, as in training


def records(rows):
    return pd.DataFrame(rows)


def make_records():
    """Two patients: P1 one hit + one empty-correct slice, P2 one miss + one FP-on-empty."""
    e = np.zeros((32, 32), bool)
    sq = square(4, 4, 6)
    rows = [
        {**metrics.slice_record(prob_from(sq), sq), "patient_id": "P1"},
        {**metrics.slice_record(prob_from(e), e), "patient_id": "P1"},
        {**metrics.slice_record(prob_from(e), sq), "patient_id": "P2"},
        {**metrics.slice_record(prob_from(sq), e), "patient_id": "P2"},
    ]
    return records(rows)


def test_overlap_and_per_patient_match_training_definitions():
    df = make_records()
    m = metrics.overlap_metrics(df)
    ref = segmentation_metrics(df[list(metrics.COUNTS)].to_numpy(), df["patient_id"].tolist())
    assert m == ref
    assert m["per_patient_dice"] == {"P1": 1.0, "P2": 0.0}
    assert m["patient_dice"] == 0.5 and m["empty_slice_fp_rate"] == 0.5
    pp = metrics.per_patient(df)
    assert pp.loc["P1", "dice"] == 1.0 and pp.loc["P2", "dice"] == 0.0


def test_boundary_metrics_count_failures():
    b = metrics.boundary_metrics(make_records())
    assert b["defined_slices"] == 1 and b["missed_slices"] == 1
    assert b["false_positive_on_empty_slices"] == 1 and b["both_empty_slices"] == 1
    assert b["patients_with_distances"] == 1 and b["patients_with_foreground"] == 2
    assert b["hd95_px"] == 0.0


def test_size_strata_edges():
    labels = metrics.stratum(np.array([0, 10, 11, 20, 21]), (10, 20))
    assert labels.tolist() == ["", "small", "medium", "medium", "large"]
    s = metrics.size_strata(make_records(), (10, 50))
    assert s["medium"]["slices"] == 2  # 36 px
    assert s["medium"]["detection_rate"] == 0.5 and s["medium"]["missed_rate"] == 0.5
    assert s["small"]["slices"] == 0 and math.isnan(s["small"]["positive_slice_dice"])


# ------------------------------------------------------------------ classification, calibration


def test_average_precision_known_values():
    labels = np.array([1, 0, 1, 0])
    assert metrics.average_precision([0.9, 0.8, 0.7, 0.6], labels) == pytest.approx(5 / 6)
    assert metrics.average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert metrics.average_precision([0.5] * 4, labels) == pytest.approx(0.5)  # ties = prevalence
    assert math.isnan(metrics.average_precision([0.1, 0.2], [0, 0]))


def test_calibration_brier_and_ece():
    labels = np.array([0, 1, 0, 1])
    perfect = metrics.calibration(labels.astype(float), labels)
    assert perfect["brier"] == 0 and perfect["ece"] == 0
    half = metrics.calibration(np.full(4, 0.5), labels)
    assert half["brier"] == 0.25 and half["ece"] == 0
    over = metrics.calibration(np.full(4, 0.9), np.array([1, 0, 0, 0]))
    assert over["ece"] == pytest.approx(0.65)
    assert metrics.calibration(np.array([1.0]), np.array([1]))["bins"][0]["bin"] == 14


def test_classification_analysis_head_and_mask():
    df = make_records().assign(cls_prob=[0.9, 0.2, 0.8, 0.1])
    c = metrics.classification_analysis(df)
    assert c["mask_derived"]["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert c["head"]["confusion"] == {"tp": 2, "fp": 0, "fn": 0, "tn": 2}
    # head positive & mask empty (P2 miss), head negative & mask present (P2 FP)
    assert c["disagreement"]["head_positive_mask_empty"] == 1
    assert c["disagreement"]["head_negative_mask_present"] == 1
    assert "head" not in metrics.classification_analysis(make_records().assign(cls_prob=np.nan))


def test_quantification_areas_and_undefined_relative_error():
    q = metrics.quantification(make_records())
    # diffs: 0, 0, -36, +36
    assert q["area_mae_px"] == 18 and q["area_bias_px"] == 0
    assert q["coverage_mae_percent"] == pytest.approx(18 / 65536 * 100)
    assert q["relative_area_error_mean"] == pytest.approx(-0.5)  # (0 + -1) / 2
    assert q["relative_error_undefined_slices"] == 2
    assert q["centroid_defined_slices"] == 1 and q["centroid_distance_px_mean"] == 0
    assert q["bland_altman"]["slices"] == 3


# ------------------------------------------------------------------ statistics


def test_wilcoxon_exact_known_values():
    assert stats.wilcoxon_signed_rank(np.arange(1, 11))["p"] == pytest.approx(2 / 1024)
    # n = 6, W+ = 15: 14 of 64 sign patterns reach |W+ − 10.5| ≥ 4.5 on each side → 0.4375
    assert stats.wilcoxon_signed_rank([1, 2, 3, 4, 5, -6])["p"] == pytest.approx(0.4375)
    tied = stats.wilcoxon_signed_rank([1, -1, 2, -2])
    assert tied["p"] == 1.0 and tied["w_plus"] == 5
    assert stats.wilcoxon_signed_rank([0, 0, 3])["n"] == 1
    assert stats.wilcoxon_signed_rank([0, 0])["p"] == 1.0
    with pytest.raises(ValueError):
        stats.wilcoxon_signed_rank(np.arange(1, 30))


def test_holm_and_bootstrap():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # monotone step-down
    assert stats.bootstrap_ci([0.2] * 16) == pytest.approx((0.2, 0.2))
    a = stats.bootstrap_ci(np.linspace(-1, 1, 16), seed=3)
    assert a == stats.bootstrap_ci(np.linspace(-1, 1, 16), seed=3) and a[0] < 0 < a[1]
    assert stats.mean_sd([1.0])["sd"] is None
    assert stats.mean_sd([1, 2, 3])["sd"] == pytest.approx(1.0)


def test_contrasts_interaction_and_channel_groups():
    table = pd.DataFrame(
        {"A1": [0.5, 0.6], "A2": [0.6, 0.7], "A3": [0.5, 0.6], "A4": [0.8, 0.9], "A5": [0.8, 0.9]},
        index=["P1", "P2"],
    )
    out = {c["contrast"]: c for c in analysis.contrasts(table, draws=200, seed=0)}
    assert out["interaction: (A4 - A3) - (A2 - A1)"]["mean_difference"] == pytest.approx(0.2)
    assert out["auxiliary classification: A5 - A4"]["patients_equal"] == 2
    assert all("p_holm" in c["wilcoxon"] for c in out.values())
    groups, group = analysis.channel_groups(
        table, {"pre_patients": ["P2"], "post_patients": ["P2"]}
    )
    assert group == {"P1": "complete", "P2": "flair_only"}
    assert (
        groups["flair_only"]["patients"] == 1 and groups["post_contrast_missing"]["patients"] == 0
    )


def test_threshold_choice_tie_rule():
    assert _choose_threshold({0.4: 0.8, 0.5: 0.7, 0.6: 0.8}) == 0.4
    assert _choose_threshold({0.45: 0.8, 0.55: 0.8, 0.5: 0.7}) == 0.45
    assert _choose_threshold({0.3: 0.8, 0.5: 0.8}) == 0.5


# ------------------------------------------------------------------ serialization


def test_records_and_results_round_trip(tmp_path):
    df = make_records().assign(experiment="x", arch="A1", seed=42, cls_prob=np.nan)
    df["slice_index"] = range(len(df))
    path = tmp_path / "r.csv.gz"
    df.to_csv(path, index=False)
    back = pd.read_csv(path)
    pd.testing.assert_frame_equal(back[df.columns], df, check_dtype=False)
    m = metrics.run_metrics(back, (10, 50))
    text = json.dumps(m, default=float)
    assert json.loads(text)["overlap"]["patient_dice"] == 0.5
    flat = analysis.flatten(m)
    assert flat["boundary.missed_slices"] == 1 and "overlap.patient_dice" in flat


def test_across_seeds_mean_sd_and_nan_exclusion():
    runs = [
        {"experiment": f"{a}s{s}", "arch": a, "seed": s}
        for a in analysis.ARCHS
        for s in (42, 43, 44)
    ]
    per = {
        r["experiment"]: {
            "overlap": {"patient_dice": 0.5 + 0.01 * (r["seed"] - 43)},
            "x": {"y": math.nan},
        }
        for r in runs
    }
    summary = analysis.across_seeds(per, runs)
    pd_ = summary["A3"]["metrics"]["overlap.patient_dice"]
    assert pd_["mean"] == pytest.approx(0.5) and pd_["sd"] == pytest.approx(0.01)
    assert pd_["values"] == pytest.approx([0.49, 0.5, 0.51])
    assert "x.y" not in summary["A3"]["metrics"]  # undefined values are not averaged
