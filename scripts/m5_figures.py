"""Publication figures for the M5 final evaluation, rebuilt from saved artifacts only.

Usage:  uv run python scripts/m5_figures.py

Inputs: docs/evidence/m5_final_evaluation.json, configs/eval/m5_test_protocol.json, the git-ignored
per-slice records and packed test masks in data/evaluation/m5/, runs/*/metrics.jsonl, and (for image
figures) the dataset cache plus GPU inference on the selected slices (no training, no tuning).

Aggregate figures (no image pixels, no identifiers) → docs/figures/m5/ (committed).
Image figures (MRI, masks, attention) → data/evaluation/m5/figures/ (git-ignored, D-016).
Example slices follow the frozen rule in the protocol ("qualitative_examples").
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brainsight.evaluation.__main__ import EVIDENCE, PROTOCOL, out_dir  # noqa: E402
from brainsight.experiments import REPO_ROOT, read_metrics, runs_root  # noqa: E402

ARCHS = ("A1", "A2", "A3", "A4", "A5")
NAMES = {
    "A1": "A1 U-Net",
    "A2": "A2 Attention",
    "A3": "A3 Transformer",
    "A4": "A4 Hybrid",
    "A5": "A5 Multi-task",
}
# validated categorical order (dataviz palette, light mode): fixed per architecture, never re-ranked
COLOR = dict(zip(ARCHS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), strict=True))
SEED_MARK = {42: "o", 43: "s", 44: "^"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PUBLIC = REPO_ROOT / "docs" / "figures" / "m5"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.axisbelow": True,
    }
)


def save(fig, name: str, private: bool = False) -> None:
    folder = out_dir() / "figures" if private else PUBLIC
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name)
    plt.close(fig)
    print(("private " if private else "") + str((folder / name).relative_to(REPO_ROOT)))


def metric(result, subset, arch, key):
    return result["subsets"][subset]["per_arch"][arch]["metrics"][key]


def footnote(fig, text: str) -> None:
    """Note placed just below the lowest tick labels of any axes (call after drawing everything)."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(r) for ax in fig.axes] + [t.get_window_extent(r) for t in fig.texts]
    bottom = min(b.transformed(inv).y0 for b in boxes)
    fig.text(0.0, bottom - 0.01, text, fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)


# ----------------------------------------------------------------------------- aggregate figures


def architecture_comparison(result):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, subset in zip(axes, ("validation", "test"), strict=True):
        S = result["subsets"][subset]
        for i, a in enumerate(ARCHS):
            m = metric(result, subset, a, "overlap.patient_dice")
            ax.errorbar(i, m["mean"], yerr=m["sd"], fmt="o", ms=7, color=COLOR[a], capsize=4, lw=2)
            for s, v in zip((42, 43, 44), m["values"], strict=True):
                ax.plot(i + 0.22, v, SEED_MARK[s], ms=4, color=COLOR[a], alpha=0.55, mec="white")
            ax.annotate(
                f"{m['mean']:.3f}",
                (i, m["mean"] - m["sd"]),
                xytext=(0, -4),
                textcoords="offset points",
                fontsize=7.5,
                color=INK,
                va="top",
                ha="center",
            )
        ax.set_xticks(range(5), [NAMES[a] for a in ARCHS], rotation=20, ha="right")
        ax.set_title(f"{subset.capitalize()} ({S['patients']} patients, {S['slices']} slices)")
        ax.set_xlim(-0.6, 4.6)
    axes[0].set_ylabel("Patient macro Dice (threshold 0.5)")
    footnote(
        fig,
        "Large marker: mean ± sample SD over seeds 42/43/44; small markers: seeds (○ 42, □ "
        "43, △ 44). "
        "Validation selected the checkpoints; test was evaluated once with the frozen protocol.",
    )
    save(fig, "fig01_architecture_comparison.png")


def seed_comparison(result):
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for i, a in enumerate(ARCHS):
        val = metric(result, "validation", a, "overlap.patient_dice")["values"]
        test = metric(result, "test", a, "overlap.patient_dice")["values"]
        for k, s in enumerate((42, 43, 44)):
            x0, x1 = i * 3 + k * 0.7, i * 3 + k * 0.7 + 0.5
            ax.plot([x0, x1], [val[k], test[k]], "-", color=COLOR[a], lw=1.5)
            ax.plot(x0, val[k], SEED_MARK[s], color="white", mec=COLOR[a], ms=6, mew=1.5)
            ax.plot(x1, test[k], SEED_MARK[s], color=COLOR[a], mec="white", ms=6)
    ax.set_xticks([i * 3 + 0.95 for i in range(5)], [NAMES[a] for a in ARCHS])
    ax.set_ylabel("Patient macro Dice")
    ax.set_title("Individual seeds: validation (hollow) → test (filled)")
    footnote(fig, "Each segment is one training run; markers ○ seed 42, □ 43, △ 44.")
    save(fig, "fig02_seed_comparison.png")


def learning_curves(protocol):
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.4), sharex=True, sharey="row")
    for j, a in enumerate(ARCHS):
        for e in (r for r in protocol["runs"] if r["arch"] == a):
            rec = read_metrics(runs_root() / e["run_dir"])
            ep = [r["epoch"] for r in rec]
            style = {42: "-", 43: "--", 44: ":"}[e["seed"]]
            axes[0, j].plot(ep, [r["train"]["seg"] for r in rec], style, color=COLOR[a], lw=1.2)
            axes[0, j].plot(
                ep, [r["validation"]["loss"]["seg"] for r in rec], style, color=MUTED, lw=1.2
            )
            axes[1, j].plot(
                ep, [r["validation"]["patient_dice"] for r in rec], style, color=COLOR[a], lw=1.2
            )
            best = e["best_epoch"]
            axes[1, j].plot(
                best,
                rec[best - 1]["validation"]["patient_dice"],
                "o",
                color=COLOR[a],
                mec="white",
                ms=6,
            )
        axes[0, j].set_title(NAMES[a])
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Segmentation loss\n(colour: train, grey: validation)")
    axes[1, 0].set_ylabel("Validation patient Dice")
    axes[1, 0].set_ylim(0.6, 0.88)
    footnote(
        fig,
        "Line style: seed 42 solid, 43 dashed, 44 dotted. Dot: validation-selected epoch "
        "(best.pt). "
        "Segmentation loss = 0.5·BCE + 0.5·soft Dice; A5's classification term is not included. "
        "Early stopping patience 15.",
    )
    save(fig, "fig03_learning_curves.png")


def patient_distributions(result):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, subset in zip(axes, ("validation", "test"), strict=True):
        dist = result["subsets"][subset]["patient_dice_distribution"]
        ax.boxplot(
            [dist[a] for a in ARCHS],
            positions=range(5),
            widths=0.5,
            showfliers=False,
            medianprops={"color": INK},
            boxprops={"color": MUTED},
            whiskerprops={"color": MUTED},
            capprops={"color": MUTED},
        )
        for i, a in enumerate(ARCHS):
            v = np.array(dist[a])
            ax.plot(
                i + rng.uniform(-0.15, 0.15, len(v)),
                v,
                "o",
                ms=4,
                color=COLOR[a],
                alpha=0.8,
                mec="white",
            )
        ax.set_xticks(range(5), [NAMES[a] for a in ARCHS], rotation=20, ha="right")
        ax.set_title(f"{subset.capitalize()}: one point per patient (n = {len(dist['A1'])})")
    axes[0].set_ylabel("Patient Dice (mean of 3 seeds)")
    footnote(
        fig, "Boxes: median and quartiles; whiskers 1.5 IQR. Patients are the unit of analysis."
    )
    save(fig, "fig04_patient_dice_distributions.png")


def paired_contrasts(result):
    test = result["subsets"]["test"]["contrasts"]
    val = {c["contrast"]: c for c in result["subsets"]["validation"]["contrasts"]}
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for i, c in enumerate(test):
        y = len(test) - 1 - i
        v = val[c["contrast"]]
        ax.errorbar(
            v["mean_difference"],
            y + 0.18,
            xerr=[[v["mean_difference"] - v["ci95"][0]], [v["ci95"][1] - v["mean_difference"]]],
            fmt="o",
            color=MUTED,
            mfc="white",
            capsize=3,
            lw=1.2,
        )
        ax.errorbar(
            c["mean_difference"],
            y - 0.12,
            xerr=[[c["mean_difference"] - c["ci95"][0]], [c["ci95"][1] - c["mean_difference"]]],
            fmt="o",
            color=INK,
            capsize=3,
            lw=1.8,
        )
        ax.text(
            0.105,
            y - 0.12,
            f"p = {c['wilcoxon']['p']:.3f}, Holm {c['wilcoxon']['p_holm']:.3f}",
            fontsize=7.5,
            va="center",
            color=INK,
        )
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(test))[::-1], [c["contrast"] for c in test])
    ax.set_xlim(-0.08, 0.16)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in patient Dice (seed-averaged), 95 % bootstrap CI")
    ax.set_title("Planned paired contrasts: test (black, n = 16) and validation (grey, n = 17)")
    footnote(
        fig,
        "Exact two-sided Wilcoxon signed-rank on test patients; Holm adjustment over the six "
        "contrasts.",
    )
    save(fig, "fig05_paired_contrasts.png")


def size_strata(result, protocol):
    edges = protocol["size_strata"]["edges_px"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"wspace": 0.35})
    strata = ("small", "medium", "large")
    for ax, (key, label) in zip(
        axes,
        (
            ("positive_slice_dice", "Positive-slice Dice"),
            ("detection_rate", "Detection rate (TP > 0)"),
        ),
        strict=True,
    ):
        for i, a in enumerate(ARCHS):
            m = [metric(result, "test", a, f"size_strata.{s}.{key}") for s in strata]
            x = np.arange(3) + (i - 2) * 0.15
            ax.errorbar(
                x,
                [v["mean"] for v in m],
                yerr=[v["sd"] for v in m],
                fmt="o",
                color=COLOR[a],
                capsize=3,
                ms=5,
                label=NAMES[a],
            )
        n = {
            s: result["subsets"]["test"]["per_run"][protocol["runs"][0]["experiment"]][
                "size_strata"
            ][s]["slices"]
            for s in strata
        }
        ax.set_xticks(
            range(3),
            [
                f"small\n≤ {edges[0]:.0f} px (n={n['small']})",
                f"medium\n(n={n['medium']})",
                f"large\n> {edges[1]:.0f} px (n={n['large']})",
            ],
        )
        ax.set_ylabel(label)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(
        "Test performance by annotated abnormality size (strata from training percentiles 33/67)",
        y=1.02,
    )
    footnote(
        fig,
        "Mean ± SD over 3 seeds; n = test slices per stratum. Slices from one patient are "
        "correlated.",
    )
    save(fig, "fig06_size_strata.png")


def empty_slice_fp(result):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, a in enumerate(ARCHS):
        for k, subset in enumerate(("validation", "test")):
            m = metric(result, subset, a, "overlap.empty_slice_fp_rate")
            x = i + (k - 0.5) * 0.3
            ax.errorbar(
                x,
                m["mean"],
                yerr=m["sd"],
                fmt="o",
                color=COLOR[a],
                mfc="white" if k == 0 else COLOR[a],
                capsize=3,
                ms=6,
            )
    ax.set_xticks(range(5), [NAMES[a] for a in ARCHS], rotation=20, ha="right")
    ax.set_ylabel("Fraction of empty slices with ≥ 1 predicted pixel")
    neg = {
        s: result["subsets"][s]["slices"]
        - result["subsets"][s]["per_arch"]["A1"]["metrics"]["overlap.positive_slices"]["mean"]
        for s in ("validation", "test")
    }
    ax.set_title(
        f"Empty-slice false positives (hollow: validation, {neg['validation']:.0f} empty slices; "
        f"filled: test, {neg['test']:.0f})",
        fontsize=9,
    )
    save(fig, "fig07_empty_slice_false_positives.png")


def roc_points(scores, labels):
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    return (
        np.r_[0, fp / (~labels).sum()],
        np.r_[0, tp / labels.sum()],
        tp / labels.sum(),
        tp / (tp + fp),
    )


def classification(test, result):
    runs5 = sorted(test[test["arch"] == "A5"]["experiment"].unique())
    runs4 = sorted(test[test["arch"] == "A4"]["experiment"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    styles = {0: "-", 1: "--", 2: ":"}
    for k, e in enumerate(runs5):
        d = test[test["experiment"] == e]
        y = (d["truth_area"] > 0).to_numpy()
        for score, color, lab in (
            (d["cls_prob"], COLOR["A5"], "A5 head"),
            (d["max_prob"], INK, "A5 mask (max p)"),
        ):
            fpr, tpr, rec, prec = roc_points(score.to_numpy(), y)
            axes[0].plot(fpr, tpr, styles[k], color=color, lw=1.3, label=lab if k == 0 else None)
            axes[1].plot(rec, prec, styles[k], color=color, lw=1.3, label=lab if k == 0 else None)
    for k, e in enumerate(runs4):
        d = test[test["experiment"] == e]
        fpr, tpr, rec, prec = roc_points(d["max_prob"].to_numpy(), (d["truth_area"] > 0).to_numpy())
        axes[0].plot(
            fpr,
            tpr,
            styles[k],
            color=COLOR["A4"],
            lw=1.3,
            label="A4 mask (max p)" if k == 0 else None,
        )
        axes[1].plot(
            rec,
            prec,
            styles[k],
            color=COLOR["A4"],
            lw=1.3,
            label="A4 mask (max p)" if k == 0 else None,
        )
    axes[0].plot([0, 1], [0, 1], color=GRID, lw=1)
    axes[0].set(
        xlabel="False-positive rate", ylabel="True-positive rate", title="ROC (test slices)"
    )
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–recall (test slices)",
        ylim=(0.5, 1.01),
    )
    for ax in axes:
        ax.grid(axis="both", color=GRID)
    axes[0].legend(fontsize=7.5, loc="lower right")
    h = {k: metric(result, "test", "A5", f"classification.head.{k}") for k in ("auroc", "auprc")}
    m = {
        k: metric(result, "test", "A5", f"classification.mask_derived.{k}")
        for k in ("auroc", "auprc")
    }
    footnote(
        fig,
        f"Line style: seed 42 solid, 43 dashed, 44 dotted. A5 head AUROC "
        f"{h['auroc']['mean']:.3f} ± "
        f"{h['auroc']['sd']:.3f}, AUPRC {h['auprc']['mean']:.3f} ± {h['auprc']['sd']:.3f}; A5 "
        f"mask-derived "
        f"AUROC {m['auroc']['mean']:.3f} ± {m['auroc']['sd']:.3f}, AUPRC "
        f"{m['auprc']['mean']:.3f} ± "
        f"{m['auprc']['sd']:.3f} (mean ± SD over seeds).",
    )
    save(fig, "fig08_classification_roc_pr.png")

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8))
    per_run = result["subsets"]["test"]["per_run"]
    for k, e in enumerate(runs5):
        for row, (kind, label) in enumerate(
            (("head", "A5 head"), ("mask_derived", "A5 mask area > 0"))
        ):
            c = per_run[e]["classification"][kind]["confusion"]
            mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
            ax = axes[row, k]
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.3)
            for (r, cc), v in np.ndenumerate(mat):
                ax.text(cc, r, str(v), ha="center", va="center", color=INK, fontsize=10)
            ax.set_xticks([0, 1], ["pred −", "pred +"])
            ax.set_yticks([0, 1], ["true −", "true +"])
            ax.grid(False)
            ax.set_title(f"{label}, seed {e[-2:]}", fontsize=8.5)
    footnote(
        fig,
        "Test slices (572 per run); threshold 0.5 for the head probability and the pixel "
        "probabilities.",
    )
    save(fig, "fig09_classification_confusion.png")


def calibration(test, result):
    from brainsight.evaluation.metrics import calibration as calib

    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for k, e in enumerate(sorted(test[test["arch"] == "A5"]["experiment"].unique())):
        d = test[test["experiment"] == e]
        c = calib(d["cls_prob"].to_numpy(), (d["truth_area"] > 0).to_numpy())
        b = pd.DataFrame(c["bins"])
        ax.plot(
            b["mean_prob"],
            b["frequency"],
            ["-o", "--s", ":^"][k],
            color=COLOR["A5"],
            ms=4,
            lw=1.2,
            label=f"seed {e[-2:]}: ECE {c['ece']:.3f}, Brier {c['brier']:.3f}",
        )
    ax.set(
        xlabel="Mean predicted probability (bin)",
        ylabel="Observed fraction with annotation",
        title="A5 classification head calibration (test)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(axis="both", color=GRID)
    ax.legend(fontsize=7.5, loc="upper left")
    footnote(
        fig,
        "15 equal-width bins; empty bins omitted. Probabilities are raw sigmoid outputs (not "
        "recalibrated).",
    )
    save(fig, "fig10_a5_calibration.png")


def best_val_runs(protocol):
    return {
        a: max(
            (r for r in protocol["runs"] if r["arch"] == a),
            key=lambda r: r["validation_patient_dice_logged"],
        )
        for a in ARCHS
    }


def area_agreement(test, protocol):
    best = best_val_runs(protocol)
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.9), sharex=True, sharey=True)
    fig2, axes2 = plt.subplots(1, 5, figsize=(12, 2.9), sharex=True, sharey=True)
    for j, a in enumerate(ARCHS):
        d = test[test["experiment"] == best[a]["experiment"]]
        d = d[(d["truth_area"] > 0) | (d["pred_area"] > 0)]
        t, p = d["truth_area"].to_numpy(float), d["pred_area"].to_numpy(float)
        ax = axes[j]
        lim = max(t.max(), p.max()) * 1.05
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1)
        ax.plot(t, p, "o", ms=3, color=COLOR[a], alpha=0.6, mec="none")
        ax.set_title(f"{NAMES[a]} s{best[a]['seed']}", fontsize=9)
        ax.grid(axis="both", color=GRID)
        diff, mean = p - t, (p + t) / 2
        bias, sd = diff.mean(), diff.std(ddof=1)
        ax2 = axes2[j]
        ax2.plot(mean, diff, "o", ms=3, color=COLOR[a], alpha=0.6, mec="none")
        for v, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
            ax2.axhline(v, color=INK, ls=ls, lw=1)
        ax2.text(
            0.03,
            0.04,
            f"bias {bias:+.0f}\nLoA {bias - 1.96 * sd:+.0f} / {bias + 1.96 * sd:+.0f}",
            transform=ax2.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=INK,
        )
        ax2.set_title(f"{NAMES[a]} s{best[a]['seed']}", fontsize=9)
        ax2.grid(axis="both", color=GRID)
    axes[0].set_ylabel("Predicted area (px)")
    fig.supxlabel("Annotated area (px)", fontsize=9, y=-0.04)
    fig2.supxlabel("Mean of predicted and annotated area (px)", fontsize=9, y=-0.04)
    axes2[0].set_ylabel("Predicted − annotated (px)")
    note = (
        "Test slices with annotated or predicted foreground; best-validation seed per "
        "architecture. "
        "Areas in pixels of a 256 × 256 slice (no physical spacing; not a volume)."
    )
    footnote(fig, note)
    footnote(fig2, note + " Lines: bias and 95 % limits of agreement.")
    save(fig, "fig11_area_predicted_vs_annotated.png")
    save(fig2, "fig12_area_bland_altman.png")


def complexity(result):
    lat = result["probes"]["latency"]
    comp = json.loads((EVIDENCE / "m5_validation_comparison.json").read_text(encoding="utf-8"))
    hours = {a["arch"]: a["train_time_h"] for a in comp["architectures"]}
    panels = (
        ("Trainable parameters (M)", {a: lat[a]["parameters"] / 1e6 for a in ARCHS}, "{:.2f}"),
        ("GPU latency, batch 1 (ms)", {a: lat[a]["gpu_ms_median"] for a in ARCHS}, "{:.1f}"),
        ("CPU latency, batch 1 (ms)", {a: lat[a]["cpu_ms_median"] for a in ARCHS}, "{:.0f}"),
        ("Training time per run (h)", {a: float(np.mean(hours[a])) for a in ARCHS}, "{:.2f}"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    for ax, (title, values, fmt) in zip(axes, panels, strict=True):
        y = np.arange(5)[::-1]
        ax.barh(y, [values[a] for a in ARCHS], color=[COLOR[a] for a in ARCHS], height=0.6)
        for yy, a in zip(y, ARCHS, strict=True):
            ax.text(
                values[a], yy, " " + fmt.format(values[a]), va="center", fontsize=7.5, color=INK
            )
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(values.values()) * 1.25)
    axes[0].set_yticks(np.arange(5)[::-1], [NAMES[a] for a in ARCHS])
    env = result["probes"]["environment"]
    footnote(
        fig,
        f"Latency: median of 100 forward passes after 10 warm-ups on one validation slice (GPU "
        f"{(env.get('gpu') or {}).get('name', 'CUDA')}, bf16 autocast; CPU fp32, "
        f"{lat['A1']['cpu_threads']} "
        f"threads). Training "
        "time: mean of the 3 seeds' summed epoch times (runs differ in epochs through early "
        "stopping).",
    )
    save(fig, "fig13_complexity_speed.png")


def transformer(result, protocol):
    probes = result["probes"]["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    labels = []
    for e in protocol["runs"]:
        if not e["model_config"]["transformer"]:
            continue
        rec = read_metrics(runs_root() / e["run_dir"])
        style = {42: "-", 43: "--", 44: ":"}[e["seed"]]
        axes[0].plot(
            [r["epoch"] for r in rec],
            [r["gamma"] for r in rec],
            style,
            color=COLOR[e["arch"]],
            lw=1.2,
        )
        labels.append((e, probes[e["experiment"]]["transformer"]))
    axes[0].axhline(0, color=MUTED, lw=1)
    axes[0].set(xlabel="Epoch", ylabel="γ (residual scale)", title="Recorded γ during training")
    x = np.arange(len(labels))
    for ax, key, title in (
        (axes[1], "relative_contribution_median", "‖γ·proj(t)‖ / ‖c‖ (median, val.)"),
        (axes[2], "ablation_delta", "Δ validation patient Dice with γ = 0"),
    ):
        ax.bar(
            x, [t[key] for _, t in labels], color=[COLOR[e["arch"]] for e, _ in labels], width=0.65
        )
        ax.set_xticks(
            x,
            [f"{e['arch']} s{e['seed']}" for e, _ in labels],
            rotation=45,
            ha="right",
            fontsize=7.5,
        )
        ax.set_title(title, fontsize=9)
    axes[2].axhline(0, color=MUTED, lw=1)
    footnote(
        fig,
        "Line style: seed 42 solid, 43 dashed, 44 dotted. Contribution: norm of the scaled "
        "Transformer "
        "branch relative to the CNN bottleneck feature per validation slice. Ablation removes "
        "the branch at "
        "inference only (no retraining); it measures dependence, not the benefit of training "
        "with it.",
    )
    save(fig, "fig14_transformer_contribution.png")


# ------------------------------------------------------------------------ image figures (private)


def select_examples(test, val, protocol):
    """The frozen qualitative rule applied to the deployment default (A2 s43)."""
    default = next(
        e["experiment"]
        for e in protocol["runs"]
        if (e["arch"], e["seed"])
        == (protocol["deployment_default"]["arch"], protocol["deployment_default"]["seed"])
    )

    def ranked(d):
        d = d[d["truth_area"] > 0].assign(
            dice=lambda x: 2 * x["tp"] / (2 * x["tp"] + x["fp"] + x["fn"])
        )
        return d.sort_values(["dice", "patient_id", "slice_index"]).reset_index(drop=True)

    pos = ranked(test[test["experiment"] == default])
    n = len(pos)
    pick = [
        ("test", "90th percentile", pos.iloc[round(0.9 * (n - 1))]),
        ("test", "median", pos.iloc[round(0.5 * (n - 1))]),
        ("test", "10th percentile", pos.iloc[round(0.1 * (n - 1))]),
        ("test", "worst positive", pos.iloc[0]),
    ]
    empty = test[(test["experiment"] == default) & (test["truth_area"] == 0)]
    fp = empty.sort_values(
        ["pred_area", "patient_id", "slice_index"], ascending=[False, True, True]
    ).iloc[0]
    pick.append(("test", "largest FP on empty slice", fp))
    audit = json.loads((EVIDENCE / "m1_dataset_audit.json").read_text(encoding="utf-8"))[
        "channel_equal_to_flair"
    ]
    flair = ranked(
        val[(val["experiment"] == default) & val["patient_id"].isin(audit["pre_patients"])]
    )
    if len(flair):  # no FLAIR-only patient in test: shown from validation, labelled as such
        pick.append(("validation", "FLAIR-only, median", flair.iloc[round(0.5 * (len(flair) - 1))]))
    return default, pick


def image_figures(test, val, protocol):
    import torch

    from brainsight.data import LGGSliceDataset, load_cache
    from brainsight.evaluation.inference import autocast, load

    default, picks = select_examples(test, val, protocol)
    arrays = load_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    packed = np.load(out_dir() / "test_pred_masks_packed.npz")
    best = best_val_runs(protocol)
    models = {a: best[a] for a in ARCHS}
    models["default"] = next(e for e in protocol["runs"] if e["experiment"] == default)
    datasets, outputs = {}, {}
    for key, e in models.items():
        model, _, cfg, pre = load(runs_root() / e["checkpoint"], device)
        for subset, _, row in picks:
            ds = datasets.setdefault(subset, LGGSliceDataset(arrays, subset, pre))
            i = next(
                k
                for k, (p, s) in enumerate(zip(ds.patient_id, ds.slice_index, strict=True))
                if p == row["patient_id"] and s == row["slice_index"]
            )
            # rerun the slice inside its evaluation batch: bf16 numerics depend on batch composition
            start = i - i % cfg.batch_size
            x = torch.stack(
                [ds[k]["image"] for k in range(start, min(start + cfg.batch_size, len(ds)))]
            )
            with torch.inference_mode(), autocast(device, cfg.precision):
                out = model(x.to(device), return_attention=True)
            prob = torch.sigmoid(out.seg_logits.float())[i - start, 0].cpu().numpy()
            att = (
                [a.float()[i - start, 0].cpu().numpy() for a in out.attention]
                if out.attention
                else None
            )
            outputs[(key, subset, i)] = (prob, att)
            if subset == "test":  # must equal the evaluated prediction
                rows = test[test["experiment"] == e["experiment"]].reset_index(drop=True)
                j = rows.index[
                    (rows["patient_id"] == row["patient_id"])
                    & (rows["slice_index"] == row["slice_index"])
                ][0]
                saved = np.unpackbits(packed[e["experiment"]][j], axis=-1)[:, :256].astype(bool)
                assert (saved == (prob > 0.5)).all(), (
                    "example prediction differs from the evaluated mask"
                )
        del model
    index = {
        (subset, r["patient_id"], r["slice_index"]): next(
            k
            for k, (p, s) in enumerate(
                zip(datasets[subset].patient_id, datasets[subset].slice_index, strict=True)
            )
            if p == r["patient_id"] and s == r["slice_index"]
        )
        for subset, _, r in picks
    }

    def overlay(flair, truth, pred):
        rgb = np.repeat(flair[..., None] / 255.0, 3, -1) * 0.85
        for m, c in (
            (pred & truth, (0.0, 0.72, 0.58)),
            (pred & ~truth, (0.96, 0.45, 0.19)),
            (~pred & truth, (0.55, 0.36, 0.85)),
        ):
            rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(c)
        return rgb

    def image(subset, row):
        k = index[(subset, row["patient_id"], row["slice_index"])]
        return datasets[subset].images[k].numpy(), datasets[subset].masks[k].numpy() > 0, k

    # 1) deployment default: MRI (FLAIR), annotation, prediction, overlay
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.6, 1.95 * len(picks)))
    for r, (subset, label, row) in enumerate(picks):
        img, truth, k = image(subset, row)
        prob, _ = outputs[("default", subset, k)]
        pred = prob > 0.5
        dice = (
            2 * (pred & truth).sum() / max(pred.sum() + truth.sum(), 1)
            if truth.any() or pred.any()
            else 1.0
        )
        for c, (title, arr, cmap) in enumerate(
            (
                ("FLAIR", img[1], "gray"),
                ("Annotation", truth, "gray"),
                ("Prediction (p > 0.5)", pred, "gray"),
                ("Overlay", overlay(img[1], truth, pred), None),
            )
        ):
            axes[r, c].imshow(arr, cmap=cmap, interpolation="nearest")
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            axes[r, c].grid(False)
            if r == 0:
                axes[r, c].set_title(title, fontsize=9)
        axes[r, 0].set_ylabel(f"{subset}\n{label}\nDice {dice:.3f}", fontsize=7.5)
    footnote(
        fig,
        f"Deployment default {default} (D-033). Overlay: green TP, orange FP, violet FN. "
        f"Slices chosen "
        "by the frozen rank rule, not by appearance. Patient-derived: not for publication.",
    )
    save(fig, "examples_deployment_default.png", private=True)

    # 2) all architectures (best-validation seeds) on the same slices
    fig, axes = plt.subplots(len(picks), 6, figsize=(11, 1.95 * len(picks)))
    for r, (subset, label, row) in enumerate(picks):
        img, truth, k = image(subset, row)
        axes[r, 0].imshow(img[1], cmap="gray")
        axes[r, 0].set_ylabel(f"{subset}\n{label}", fontsize=7.5)
        for c, a in enumerate(ARCHS, 1):
            pred = outputs[(a, subset, k)][0] > 0.5
            dice = (
                2 * (pred & truth).sum() / max(pred.sum() + truth.sum(), 1)
                if truth.any() or pred.any()
                else 1.0
            )
            axes[r, c].imshow(overlay(img[1], truth, pred), interpolation="nearest")
            axes[r, c].set_xlabel(f"Dice {dice:.3f}", fontsize=7.5)
            if r == 0:
                axes[r, c].set_title(f"{NAMES[a]} s{best[a]['seed']}", fontsize=8.5)
        if r == 0:
            axes[r, 0].set_title("FLAIR", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
    footnote(
        fig,
        "Green TP, orange FP, violet FN. Best-validation seed per architecture. Patient-derived.",
    )
    save(fig, "examples_all_architectures.png", private=True)

    # 3) attention coefficients (A2, A4, A5): finest (256 px) and coarsest (32 px) gate
    gated = [a for a in ARCHS if best[a]["model_config"]["attention_gates"]]
    fig, axes = plt.subplots(len(picks), 1 + 2 * len(gated), figsize=(12, 1.95 * len(picks)))
    for r, (subset, label, row) in enumerate(picks):
        img, truth, k = image(subset, row)
        axes[r, 0].imshow(img[1], cmap="gray")
        axes[r, 0].contour(truth, levels=[0.5], colors=["#f2a600"], linewidths=0.8)
        axes[r, 0].set_ylabel(f"{subset}\n{label}", fontsize=7.5)
        for g, a in enumerate(gated):
            att = outputs[(a, subset, k)][1]
            for h, level in enumerate((0, 3)):
                ax = axes[r, 1 + 2 * g + h]
                ax.imshow(att[level], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
                ax.contour(
                    truth[:: 1 << level, :: 1 << level],
                    levels=[0.5],
                    colors=["white"],
                    linewidths=0.6,
                )
                if r == 0:
                    ax.set_title(f"{a} α {256 >> level} px", fontsize=8.5)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
    footnote(
        fig,
        "Attention coefficients α ∈ [0, 1] (viridis) of the finest and coarsest gates; contour: "
        "annotation. Best-validation seeds. Patient-derived.",
    )
    save(fig, "attention_maps.png", private=True)
    return [(s, label, row.get("dice", None)) for s, label, row in picks]


def main() -> None:
    result = json.loads((EVIDENCE / "m5_final_evaluation.json").read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    test = pd.read_csv(out_dir() / "test_records.csv.gz")
    val = pd.read_csv(out_dir() / "validation_records.csv.gz")
    architecture_comparison(result)
    seed_comparison(result)
    learning_curves(protocol)
    patient_distributions(result)
    paired_contrasts(result)
    size_strata(result, protocol)
    empty_slice_fp(result)
    classification(test, result)
    calibration(test, result)
    area_agreement(test, protocol)
    complexity(result)
    transformer(result, protocol)
    picks = image_figures(test, val, protocol)
    print(
        "examples:",
        [(s, label, None if d is None else round(float(d), 3)) for s, label, d in picks],
    )


if __name__ == "__main__":
    main()
