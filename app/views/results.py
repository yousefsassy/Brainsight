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

STATUS_ORDER = ["completed", "running", "interrupted", "failed", "incomplete", "unreadable"]

rows = services.runs()
active = services.training_active()
ui.page_header(
    "04 · Experimental Results",
    "Training and validation evidence",
    "Read live from the run directories (refreshes every 10 s). All metrics on this page are "
    "validation metrics used for model selection; the test set has not been evaluated.",
    ui.chip("training active", "running") if active else ui.chip("no training running", "ok"),
)
if not rows:
    ui.note(
        "info", "No runs found", f"No run directories below {services.experiments.runs_root()}."
    )
    st.stop()

counts = Counter(r["status"] for r in rows)
ui.kpis(
    [(str(counts[s]), f"{s} runs") for s in STATUS_ORDER if counts[s]]
    + [(str(len(rows)), "run directories")]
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
archs = list(dict.fromkeys(p["arch"] for p in plan))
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
done = [r for r in rows if r["status"] == "completed" and not r["development"]]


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
                ", ".join(str(r["seed"]) for r in group),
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
            "Seeds",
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
        numeric={1, 3, 4, 5, 6, 7, 8, 9, 10},
    )
    st.caption(
        "Mean ± sample SD over seeds; with one seed (n = 1) the single value is shown and no SD "
        "is computed. Parameter counts are measured (M3 profile). Values are validation metrics "
        "at each run's best epoch; they are not test results."
    )

# ---- per-run table --------------------------------------------------------------------------
ui.section("Per-run results")
show_dev = st.toggle("Include development runs (pilots, smoke tests)", key="res_dev")
listed = [r for r in rows if show_dev or not r["development"]]
ui.table(
    [
        "Experiment",
        "Status",
        "Epochs",
        "Best epoch",
        "Val patient Dice",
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
            ui.fmt(best(r, "global_dice"), 4),
            ui.fmt(best(r, "iou"), 4),
            ui.fmt(r["train_time_h"], 2),
            ui.fmt(r["median_epoch_s"], 1),
            r["stop_reason"] or (r["error"] or "—")[:80],
        ]
        for r in listed
    ],
    numeric={2, 3, 4, 5, 6, 7, 8},
    raw={1},
)
st.caption(
    "* running: best so far, provisional. Global Dice and IoU are available once a run finishes."
)

# ---- curves ---------------------------------------------------------------------------------
ui.section("Training curves")
labels = {
    r["run_dir"]: f"{r['arch']} s{r['seed']} · {r['variant']} · {r['status']}" for r in listed
}
chosen = st.multiselect(
    "Runs",
    list(labels),
    default=[k for k in labels if not next(r for r in listed if r["run_dir"] == k)["development"]],
    format_func=labels.get,
    key="res_runs",
)
records = []
for key in chosen:
    r = next(x for x in listed if x["run_dir"] == key)
    for rec in services.metrics(key):
        val = rec.get("validation") or {}
        records.append(
            {
                "run": labels[key],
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
    ui.note("info", "No epochs recorded for the selected runs")
else:
    df = pd.DataFrame(records)
    present = [a for a in ui.ARCH_COLORS if a in set(df["arch"])]
    color = alt.Color(
        "arch:N",
        scale=alt.Scale(domain=present, range=[ui.ARCH_COLORS[a] for a in present]),
        title="architecture",
    )

    def curve(y: str, title: str, log: bool = False, data: pd.DataFrame = df):
        data = data.dropna(subset=[y])
        scale = alt.Scale(type="log") if log else alt.Scale(zero=False)
        return (
            alt.Chart(data, title=title)
            .mark_line(strokeWidth=1.6)
            .encode(
                x=alt.X("epoch:Q", title="epoch"),
                y=alt.Y(f"{y}:Q", title=None, scale=scale),
                color=color,
                strokeDash=alt.StrokeDash("seed:N", title="seed"),
                detail="run:N",
                tooltip=["run:N", "epoch:Q", alt.Tooltip(f"{y}:Q", format=".5g")],
            )
        )

    left, right = st.columns(2, gap="medium")
    with left:
        st.altair_chart(ui.style_chart(curve("train_loss", "Training loss (BCE + Dice)")))
        best_points = (
            alt.Chart(df[df["best"]])
            .mark_point(filled=True, size=46, shape="diamond")
            .encode(
                x="epoch:Q", y="val_dice:Q", color=color, tooltip=["run:N", "epoch:Q", "val_dice:Q"]
            )
        )
        st.altair_chart(
            ui.style_chart(
                alt.layer(curve("val_dice", "Validation patient Dice (◆ best epoch)"), best_points)
            )
        )
    with right:
        st.altair_chart(ui.style_chart(curve("val_loss", "Validation loss (BCE + Dice)")))
        st.altair_chart(ui.style_chart(curve("lr", "Learning rate (log scale)", log=True)))
    if df["gamma"].notna().any():
        st.altair_chart(
            ui.style_chart(curve("gamma", "Transformer residual scale γ (A3–A5)"), height=200)
        )
    else:
        st.caption("Transformer γ: no Transformer run (A3–A5) among the selected runs.")

# ---- test set -------------------------------------------------------------------------------
ui.section("Test set", "reserved for the final evaluation")
ui.note(
    "info",
    "Not evaluated",
    "The 16 test patients are used once, for the final evaluation of frozen configurations after "
    "explicit authorization (M9). This page reads no test-set artifact and shows no test number.",
)
