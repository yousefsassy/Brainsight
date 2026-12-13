"""Page 4: training curves, completion status and validation tables read from runs/ artifacts.

Reads JSON only (no PyTorch). Runs that are still training are labelled provisional; failed,
interrupted and incomplete runs are never counted as results.
"""

from __future__ import annotations

import statistics
import tomllib
from collections import Counter

import altair as alt
import pandas as pd
import services
import streamlit as st
import ui

rows = services.runs()
active = services.training_active()
final = services.evidence("m5_final_evaluation.json")  # aggregates only, no identifiers
ui.page_header(
    "04 · Experimental Results",
    "Training, validation and final test evidence",
    "Training curves and validation metrics are read live from the run directories; validation "
    "selected every checkpoint. "
    + (
        "The single test evaluation (frozen protocol) is reported separately at the end."
        if final
        else "The test set has not been evaluated."
    ),
    ui.chip("training active", "running") if active else ui.chip("no training running", "ok"),
)
if not rows:
    ui.note(
        "info", "No runs found", f"No run directories below {services.experiments.runs_root()}."
    )
    st.stop()


def test_pdice(arch: str) -> float:
    return final["subsets"]["test"]["per_arch"][arch]["metrics"]["overlap.patient_dice"]["mean"]


main = [r for r in rows if not r["development"]]
counts = Counter(r["status"] for r in main)
done = [r for r in main if r["status"] == "completed"]
by_arch = {a: [r for r in done if r["arch"] == a] for a in sorted({r["arch"] for r in done})}
pdice = {a: statistics.mean(r["best_patient_dice"] for r in g) for a, g in by_arch.items()}
top = max(pdice, key=pdice.get) if pdice else None
problems = sum(counts[s] for s in ("failed", "interrupted", "incomplete", "unreadable"))
ui.kpis(
    [
        (f"{counts['completed']} / {len(main)}", "main runs completed"),
        (str(problems), "failed, interrupted or incomplete"),
        (f"{top} {pdice[top]:.4f}" if top else "—", "highest mean validation patient Dice"),
        (
            f"{services.DEFAULT_ARCH} {pdice[services.DEFAULT_ARCH]:.4f}"
            if services.DEFAULT_ARCH in pdice
            else services.DEFAULT_ARCH,
            "default model in the app (D-033)",
        ),
        (
            f"{final['subsets']['test']['ranking_by_mean_patient_dice'][0]} "
            + f"{test_pdice(final['subsets']['test']['ranking_by_mean_patient_dice'][0]):.4f}"
            if final
            else "not evaluated",
            "highest mean test patient Dice (once)" if final else "test set (16 patients)",
        ),
    ]
)

# ---- completion status against the M5 queue plan ------------------------------------------
ui.section("M5 completion status", "configs/queue/m5_main.toml")
try:
    plan = tomllib.loads(services.QUEUE_PLAN.read_text(encoding="utf-8"))["runs"]
except (OSError, ValueError, KeyError) as exc:
    plan = []
    ui.note("warn", "Queue plan unreadable", str(exc))
latest = {}
for r in sorted(rows, key=lambda r: r["run_dir"]):  # run directories start with a timestamp
    if not r["development"]:
        latest[(r["arch"], r["seed"])] = r
archs = sorted({p["arch"] for p in plan})
seeds = sorted({p["seed"] for p in plan})
planned = {(p["arch"], p["seed"]) for p in plan}


def cell(arch: str, seed: int) -> str:
    r = latest.get((arch, seed))
    if r is None:
        return ui.chip("pending", "pending") if (arch, seed) in planned else "—"
    dice = r["best_patient_dice"]
    detail = {
        "completed": f"val pDice {dice:.4f} · epoch {r['best_epoch']}" if dice is not None else "",
        "running": f"epoch {r['epochs']} · best so far {dice:.4f}"
        if dice is not None
        else "starting",
    }.get(r["status"], f"{r['epochs']} epochs · {r['stop_reason'] or r['error'] or 'no summary'}")
    return ui.chip(r["status"], r["status"]) + f"<small>{ui.esc(detail)}</small>"


if plan:
    st.html(
        '<table class="bs-table bs-matrix"><thead><tr><th>Architecture</th>'
        + "".join(f"<th>seed {s}</th>" for s in seeds)
        + "</tr></thead><tbody>"
        + "".join(
            f"<tr><td>{ui.esc(a)}</td>"
            + "".join(f'<td class="cell">{cell(a, s)}</td>' for s in seeds)
            + "</tr>"
            for a in archs
        )
        + "</tbody></table>"
    )
for q in services.queue():
    current = q.get("current") or {}
    st.caption(
        f"Queue {q.get('queue')}: state {q.get('state')}, started {q.get('started')}, "
        f"{len(q.get('done', []))} runs finished"
        + (f", running {current.get('experiment')}" if current else "")
        + (
            " (queue process no longer holds its lock)"
            if q.get("state") == "running" and not active
            else ""
        )
    )

# ---- architecture comparison (completed main runs only) -------------------------------------
ui.section("Architecture comparison", "completed M5 runs · best epoch by validation patient Dice")
profile = services.evidence("m3_model_profile.json") or {}
params = {b["arch"]: b["params"] for b in profile.get("benchmark", [])}


def mean_sd(values: list[float]) -> str:
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def best(r: dict, key: str):
    return (r["best_validation"] or {}).get(key)


if not done:
    ui.note("info", "No completed M5 run yet", "Rows appear as soon as a run writes its summary.")
else:
    table = []
    for arch in sorted({r["arch"] for r in done}):
        group = [r for r in done if r["arch"] == arch]

        def vals(key, group=group):
            return [v for r in group if (v := best(r, key)) is not None]

        table.append(
            [
                arch,
                len(group),
                mean_sd([r["best_patient_dice"] for r in group]),
                mean_sd(vals("global_dice")),
                mean_sd(vals("iou")),
                mean_sd(vals("precision")),
                mean_sd(vals("recall")),
                mean_sd(vals("empty_slice_fp_rate")),
                ui.fmt(params.get(arch)),
                ui.fmt(mean([r["train_time_h"] for r in group]), 2),
            ]
        )
    ui.table(
        [
            "Arch",
            "n",
            "Patient Dice",
            "Global Dice",
            "IoU",
            "Precision",
            "Recall",
            "Empty-slice FP rate",
            "Parameters",
            "Train h (mean)",
        ],
        table,
        numeric={1, 2, 3, 4, 5, 6, 7, 8, 9},
        highlight={i for i, r in enumerate(table) if r[0] == services.DEFAULT_ARCH},
    )
    st.caption(
        "Mean ± sample SD over seeds 42–44 (n per architecture); with one seed (n = 1) the "
        "single value is shown and no SD is computed. Parameter counts are measured (M3 "
        "profile). Values are validation metrics at each run's best epoch; they are not test "
        "results. Highlighted: the app's default architecture."
    )

    dots, notes = st.columns([1.25, 1], gap="large")
    with dots:
        seeds_df = pd.DataFrame(
            [
                {"arch": r["arch"], "seed": str(r["seed"]), "patient_dice": r["best_patient_dice"]}
                for r in done
            ]
        )
        means_df = pd.DataFrame([{"arch": a, "patient_dice": v} for a, v in pdice.items()])
        present = list(pdice)
        color = alt.Color(
            "arch:N",
            scale=alt.Scale(domain=present, range=[ui.ARCH_COLORS[a] for a in present]),
            legend=None,
        )
        y = alt.Y("arch:N", title=None, sort=present)
        x_scale = alt.Scale(zero=False, nice=False, padding=12)
        seeds_layer = (
            alt.Chart(seeds_df)
            .mark_circle(size=70, opacity=0.85)
            .encode(
                x=alt.X("patient_dice:Q", title="validation patient Dice", scale=x_scale),
                y=y,
                color=color,
                tooltip=["arch:N", "seed:N", alt.Tooltip("patient_dice:Q", format=".4f")],
            )
        )
        mean_layer = (
            alt.Chart(means_df)
            .mark_tick(thickness=2, size=22, color=ui.TEXT)
            .encode(x="patient_dice:Q", y=y, tooltip=[alt.Tooltip("patient_dice:Q", format=".4f")])
        )
        st.altair_chart(
            ui.style_chart(
                alt.layer(seeds_layer, mean_layer, title="Per-seed best validation patient Dice"),
                height=200,
            ),
            theme=None,
        )
        st.caption("Dots: one per seed (42, 43, 44). White tick: mean over seeds.")
    with notes:
        ui.section("Reading the comparison", "validation only")

        def delta(a: str, b: str) -> str:
            return f"{pdice[a] - pdice[b]:+.4f}" if a in pdice and b in pdice else "—"

        sds = [
            statistics.stdev(r["best_patient_dice"] for r in g)
            for g in by_arch.values()
            if len(g) > 1
        ]
        sd = f"{statistics.mean(sds):.4f}" if sds else "—"
        ranked = sorted(pdice, key=pdice.get, reverse=True)
        a5_rank = (
            "is the weakest segmenter"
            if ranked and ranked[-1] == "A5"
            else f"ranks {ranked.index('A5') + 1} of {len(ranked)}"
            if "A5" in ranked
            else "has no completed run"
        )
        st.markdown(
            f"- **No clear winner among A2, A3 and A4.** Their means differ by less than the "
            f"typical seed SD (mean SD {sd}); A1 trails A2 by "
            f"{delta('A2', 'A1').lstrip('+')}. Three seeds cannot separate these statistically.\n"
            f"- **Transformer bottleneck: limited effect.** A3 − A1 = {delta('A3', 'A1')}, "
            f"A4 − A2 = {delta('A4', 'A2')}.\n"
            f"- **Attention gates:** A2 − A1 = {delta('A2', 'A1')}, "
            f"A4 − A3 = {delta('A4', 'A3')}.\n"
            f"- **Multi-task A5 {a5_rank}** (A5 − A4 = {delta('A5', 'A4')}): adding the slice "
            "classifier did not improve segmentation in this protocol, a negative result.\n"
            "- **Default A2** is a practical choice (fewer parameters than A3, higher global Dice, "
            "fewer empty-slice false positives), not evidence that A2 is superior."
        )

# ---- final test evaluation (frozen protocol, evaluated once) --------------------------------
ui.section("Final test evaluation", "frozen protocol · 16 test patients · evaluated once")
if not final:
    ui.note("info", "Test set not evaluated", "docs/evidence/m5_final_evaluation.json is absent.")
else:
    V, T = final["subsets"]["validation"], final["subsets"]["test"]
    order = list(T["per_arch"])

    def ms(subset: dict, arch: str, key: str, digits: int = 4) -> str:
        m = subset["per_arch"][arch]["metrics"].get(key)
        return f"{m['mean']:.{digits}f} ± {m['sd']:.{digits}f}" if m else "—"

    ui.note(
        "info",
        "Validation and test are separate",
        "Checkpoints, thresholds, size strata and the default model were fixed on validation and "
        "committed before the test set was read. A different test ranking is a research finding; "
        f"the app default stays {services.DEFAULT_ARCH} (D-033). Mean ± SD over 3 seeds.",
    )
    default = {i for i, a in enumerate(order) if a == services.DEFAULT_ARCH}
    ui.table(
        [
            "Arch",
            "Val patient Dice",
            "Test patient Dice",
            "Global Dice",
            "IoU",
            "Precision",
            "Recall",
            "Positive-slice Dice",
            "Empty-slice FP",
            "HD95 px",
            "ASSD px",
            "Missed / run",
        ],
        [
            [a, ms(V, a, "overlap.patient_dice"), ms(T, a, "overlap.patient_dice")]
            + [
                ms(T, a, f"overlap.{k}")
                for k in (
                    "global_dice",
                    "iou",
                    "precision",
                    "recall",
                    "positive_slice_dice",
                    "empty_slice_fp_rate",
                )
            ]
            + [
                ms(T, a, "boundary.hd95_px", 2),
                ms(T, a, "boundary.assd_px", 2),
                ms(T, a, "boundary.missed_slices", 1),
            ]
            for a in order
        ],
        numeric=set(range(1, 12)),
        highlight=default,
    )
    st.caption(
        f"Test: {T['slices']} slices, {T['patients']} patients; threshold 0.5. HD95/ASSD in pixels "
        "over slices where both masks are non-empty; 'missed' = annotated slice with an empty "
        "prediction (counted, not dropped). No physical units: the data has no pixel spacing."
    )
    ui.table(
        [
            "Planned contrast (patient Dice)",
            "Test Δ",
            "95 % bootstrap CI",
            "Wilcoxon p",
            "Holm p",
            "Validation Δ",
        ],
        [
            [
                c["contrast"],
                f"{c['mean_difference']:+.4f}",
                f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]",
                f"{c['wilcoxon']['p']:.4f}",
                f"{c['wilcoxon']['p_holm']:.4f}",
                f"{v['mean_difference']:+.4f}",
            ]
            for c, v in zip(T["contrasts"], V["contrasts"], strict=True)
        ],
        numeric={1, 2, 3, 4, 5},
    )
    st.caption(
        "Unit: patient (Dice averaged over the 3 seeds); 16 test / 17 validation patients. Exact "
        "Wilcoxon signed-rank, Holm over the six planned contrasts. Small differences with "
        "intervals spanning 0 are inconclusive, not evidence of equivalence."
    )
    strata = ("small", "medium", "large")
    left, right = st.columns(2, gap="large")
    with left:
        ui.table(
            ["Arch", "Test pDice @ 0.5", "@ validation threshold"] + [f"{s} Dice" for s in strata],
            [
                [
                    a,
                    ms(T, a, "overlap.patient_dice"),
                    ms(T, a, "overlap_secondary_threshold.patient_dice"),
                ]
                + [ms(T, a, f"size_strata.{s}.positive_slice_dice", 3) for s in strata]
                for a in order
            ],
            numeric={1, 2, 3, 4, 5},
            highlight=default,
        )
        st.caption(
            "Secondary threshold: chosen per run on validation (reported separately, never "
            "replacing 0.5). Size strata: training-set percentiles 33/67 of annotated area."
        )
    with right:
        head = "classification.head"
        mask = "classification.mask_derived"
        ui.table(
            ["Slice presence (test)", "AUROC", "AUPRC", "Accuracy", "F1", "Brier", "ECE"],
            [
                ["A5 classifier head"]
                + [
                    ms(T, "A5", f"{head}.{k}", 3)
                    for k in ("auroc", "auprc", "accuracy", "f1", "brier", "ece")
                ],
            ]
            + [
                [f"{a} mask (max p)"]
                + [ms(T, a, f"{mask}.{k}", 3) for k in ("auroc", "auprc", "accuracy", "f1")]
                + ["—", "—"]
                for a in order
            ],
            numeric={1, 2, 3, 4, 5, 6},
        )
        st.caption(
            "Mask-derived presence: maximum pixel probability (> 0.5 ⇔ predicted area > 0). "
            "Calibration only for the A5 head; probabilities are raw, not recalibrated."
        )
    prov = final["provenance"]
    st.caption(
        f"Evaluated once at commit {prov['evaluation_commit'][:7]} ({prov['started']}), protocol "
        f"{final['protocol']} (SHA-256 {final['protocol_sha256'][:12]}), {prov['runs_evaluated']} "
        "checkpoints hash-verified. Figures: docs/figures/m5/. Evidence: "
        "docs/evidence/m5_final_evaluation.json."
    )


# ---- per-run table --------------------------------------------------------------------------
ui.section("Per-run results", "global Dice and IoU: validation")
test_run = (
    {e: m["overlap"]["patient_dice"] for e, m in final["subsets"]["test"]["per_run"].items()}
    if final
    else {}
)
show_dev = st.toggle("Include development runs (pilots, smoke tests)", key="res_dev")
listed = sorted(
    (r for r in rows if show_dev or not r["development"]),
    key=lambda r: (r["development"], str(r["arch"]), r["seed"] or 0, r["run_dir"]),
)
ui.table(
    [
        "Experiment",
        "Status",
        "Epochs",
        "Best epoch",
        "Val patient Dice",
        "Test patient Dice",
        "Global Dice",
        "IoU",
        "Train h",
        "s / epoch",
        "Stop reason",
    ],
    [
        [
            r["experiment"],
            ui.chip(r["status"], r["status"])
            + (" " + ui.chip("dev", "development") if r["development"] else ""),
            ui.fmt(r["epochs"]),
            ui.fmt(r["best_epoch"]),
            ui.fmt(r["best_patient_dice"], 4) + (" *" if r["status"] == "running" else ""),
            ui.fmt(test_run.get(r["experiment"]), 4),
            ui.fmt(best(r, "global_dice"), 4),
            ui.fmt(best(r, "iou"), 4),
            ui.fmt(r["train_time_h"], 2),
            ui.fmt(r["median_epoch_s"], 1),
            r["stop_reason"] or (r["error"] or "—")[:80],
        ]
        for r in listed
    ],
    numeric={2, 3, 4, 5, 6, 7, 8, 9},
    raw={1},
)
if any(r["status"] == "running" for r in listed):
    st.caption(
        "* running: best so far, provisional. Global Dice and IoU are available once a run "
        "finishes."
    )

# ---- curves ---------------------------------------------------------------------------------
ui.section("Training curves", "one panel per architecture · line style = seed")
records = []
for r in listed:
    for rec in services.metrics(r["run_dir"]):
        val = rec.get("validation") or {}
        records.append(
            {
                "run": f"{r['arch']} s{r['seed']} · {r['variant']}",
                "arch": r["arch"],
                "seed": str(r["seed"]),
                "epoch": rec.get("epoch"),
                "train_loss": (rec.get("train") or {}).get("seg"),
                "val_loss": (val.get("loss") or {}).get("seg"),
                "val_dice": val.get("patient_dice"),
                "lr": rec.get("lr"),
                "gamma": rec.get("gamma") if isinstance(rec.get("gamma"), (int, float)) else None,
                "best": rec.get("epoch") == r["best_epoch"],
            }
        )
if not records:
    ui.note("info", "No epochs recorded yet")
else:
    df = pd.DataFrame(records)
    present = [a for a in ui.ARCH_COLORS if a in set(df["arch"])]
    color = alt.Color(
        "arch:N",
        scale=alt.Scale(domain=present, range=[ui.ARCH_COLORS[a] for a in present]),
        legend=None,
    )
    color_legend = alt.Color(
        "arch:N",
        scale=alt.Scale(domain=present, range=[ui.ARCH_COLORS[a] for a in present]),
        legend=alt.Legend(orient="top", title=None),
    )
    dash = alt.StrokeDash("seed:N", title="seed", legend=alt.Legend(orient="top"))
    panel_w = 196

    def facets(layer, data: pd.DataFrame, title: str, height: int = 150):
        """Small multiples: ``layer`` is built without data (Vega-Lite facets need it on top)."""
        return ui.style_chart(
            layer.properties(width=panel_w, height=height).facet(
                column=alt.Column("arch:N", title=None, sort=present), data=data, title=title
            ),
            height=None,
        )

    def lines(y: str, y_title: str | None, scale: alt.Scale, data: pd.DataFrame | None = None):
        # standalone charts (data given) need the architecture legend; facet panels are labelled
        return (
            (alt.Chart() if data is None else alt.Chart(data))
            .transform_filter(f"isValid(datum.{y})")
            .mark_line(strokeWidth=1.5)
            .encode(
                x=alt.X("epoch:Q", title="epoch"),
                y=alt.Y(
                    f"{y}:Q",
                    title=y_title,
                    scale=scale,
                    axis=alt.Axis(format=".0e", tickCount=4) if y == "lr" else alt.Axis(),
                ),
                color=color if data is None else color_legend,
                strokeDash=dash,
                detail="run:N",
                tooltip=["run:N", "epoch:Q", alt.Tooltip(f"{y}:Q", format=".4f")],
            )
        )

    dice_scale = alt.Scale(domain=[0.6, 0.9], clamp=True)
    best_points = (
        alt.Chart()
        .transform_filter("datum.best")
        .mark_point(filled=True, size=40, shape="diamond", color=ui.TEXT)
        .encode(
            x="epoch:Q",
            y=alt.Y("val_dice:Q", scale=dice_scale),
            tooltip=["run:N", "epoch:Q", alt.Tooltip("val_dice:Q", format=".4f")],
        )
    )
    st.altair_chart(
        facets(
            alt.layer(lines("val_dice", "patient Dice", dice_scale), best_points),
            df,
            "Validation patient Dice (axis clipped to 0.6–0.9; ◆ selected epoch)",
        ),
        theme=None,
    )
    loss = df.melt(
        id_vars=["run", "arch", "seed", "epoch"],
        value_vars=["train_loss", "val_loss"],
        var_name="split",
        value_name="loss",
    ).dropna(subset=["loss"])
    loss["split"] = loss["split"].map({"train_loss": "train", "val_loss": "validation"})
    loss_layer = (
        alt.Chart()
        .mark_line(strokeWidth=1.4)
        .encode(
            x=alt.X("epoch:Q", title="epoch"),
            y=alt.Y("loss:Q", title="BCE + Dice", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "split:N",
                scale=alt.Scale(domain=["train", "validation"], range=[ui.MUTED, ui.TEAL]),
                legend=alt.Legend(orient="top", title=None),
            ),
            detail="run:N",
            tooltip=["run:N", "split:N", "epoch:Q", alt.Tooltip("loss:Q", format=".4f")],
        )
    )
    st.altair_chart(
        facets(loss_layer, loss, "Segmentation loss: training vs validation"), theme=None
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.altair_chart(
            ui.style_chart(
                lines("lr", None, alt.Scale(type="log"), df).properties(
                    title="Learning rate (log scale; ReduceLROnPlateau)"
                ),
                height=200,
            ),
            theme=None,
        )
    with right:
        if df["gamma"].notna().any():
            st.altair_chart(
                ui.style_chart(
                    lines("gamma", None, alt.Scale(zero=False), df).properties(
                        title="Transformer residual scale γ (A3–A5; initialised at 0)"
                    ),
                    height=200,
                ),
                theme=None,
            )
        else:
            st.caption("Transformer γ: no Transformer run (A3–A5) recorded.")

# ---- test set -------------------------------------------------------------------------------
ui.section("Test set", "reserved for the final evaluation")
ui.note(
    "info",
    "Not evaluated",
    "The 16 test patients are used once, for the final evaluation of frozen configurations after "
    "explicit authorization (M9). This page reads no test-set artifact and shows no test number.",
)
