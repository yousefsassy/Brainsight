"""Page 3: several checkpoints on the same validation slice, side by side."""

from __future__ import annotations

import services
import streamlit as st
import ui

from brainsight.inference import CHANNELS, FLAIR
from brainsight.models import ARCHITECTURES, count_parameters
from brainsight.quantification import (
    agreement_overlay,
    attention_overlay,
    compare_masks,
    measure_mask,
    overlay,
)

MAX_MODELS = 5
REPEATS = 3

ui.page_header(
    "03 · Architecture Comparison",
    "Same slice, several models",
    "Each checkpoint processes the identical validation slice with the preprocessing recorded in "
    "that checkpoint. One slice illustrates behaviour; it does not rank architectures — "
    "validation-set metrics are on the Experimental Results page.",
    ui.chip("validation data only", "info"),
)

c_slice, c_models, c_view = st.columns([1.1, 1.5, 1], gap="medium")
picked = None
with c_slice:
    ui.section("Validation slice")
    try:
        picked = services.pick_example("cmp")
    except Exception as exc:
        ui.note("error", "Validation slices unavailable", f"{type(exc).__name__}: {exc}")
with c_models:
    ui.section("Checkpoints")
    include_all = st.toggle("Include development and incomplete checkpoints", key="cmp_all")
    rows = {r["run_dir"]: r for r in services.checkpoints(include_all)}
    # one checkpoint per architecture: its best validation seed (the M5 selection rule)
    archs = sorted({r["arch"] for r in rows.values()})
    default = [services.best_checkpoint(list(rows.values()), a)["run_dir"] for a in archs]
    selected = st.multiselect(
        f"Models (up to {MAX_MODELS})",
        list(rows),
        default=default[:MAX_MODELS],
        format_func=lambda k: (
            f"{rows[k]['arch']} · s{rows[k]['seed']}"
            + ("" if services.checkpoint_kind(rows[k]) == "completed" else " · dev")
        ),
        help="Preselected: the best validation seed of each architecture.",
        max_selections=MAX_MODELS,
        key="cmp_sel",
    )
    if not rows:
        ui.note("info", "No loadable checkpoint", "Completed M5 runs appear here automatically.")
    st.caption(
        f"Models run one after another on CPU (at most {services.MAX_MODELS} kept in memory). "
        f"Latency: median of {REPEATS} timed passes after one warm-up, preprocessing included."
    )
with c_view:
    ui.section("Display")
    seq = st.segmented_control(
        "Sequence",
        [0, 1, 2],
        format_func=ui.SEQ_SHORT.__getitem__,
        default=FLAIR,
        key="cmp_seq",
        width="stretch",
    )
    seq = FLAIR if seq is None else seq
    threshold = st.slider("Mask threshold · p >", 0.05, 0.95, 0.5, 0.05, key="cmp_thr")
    attention = st.toggle("Attention maps (A2, A4, A5)", key="cmp_attn")
    run = st.button(
        "Run comparison",
        type="primary",
        disabled=picked is None or not selected,
        icon=":material/play_arrow:",
        width="stretch",
    )

if run:
    row, image, truth = picked
    results, progress = [], st.progress(0.0, text="Preparing …")
    for i, key in enumerate(selected):
        ckpt = rows[key]
        progress.progress(i / len(selected), text=f"{ckpt['arch']} seed {ckpt['seed']} …")
        try:
            loaded = services.load(ckpt)
            gates = ARCHITECTURES[ckpt["arch"]].attention_gates
            pred, ms = services.infer(loaded, image, attention and gates, repeats=REPEATS)
            params = count_parameters(loaded.model)
        except Exception as exc:
            results.append({"ckpt": ckpt, "error": f"{type(exc).__name__}: {exc}"})
        else:
            results.append({"ckpt": ckpt, "pred": pred, "ms": ms, "params": params})
        finally:
            loaded = None  # the bounded cache keeps at most MAX_MODELS networks alive
    progress.empty()
    st.session_state["comparison"] = {
        "source": f"{row['patient_id']}_{row['slice_index']}.tif",
        "image": image,
        "truth": truth,
        "results": results,
    }

comparison = st.session_state.get("comparison")
if comparison is None and picked is None:
    st.stop()
if comparison is None:  # preview of the chosen slice until a comparison exists
    row, image, truth = picked
    source = f"{row['patient_id']}_{row['slice_index']}.tif"
else:
    image, truth, source = comparison["image"], comparison["truth"], comparison["source"]
base = ui.sequence_view(image, seq)
name = CHANNELS[seq]
cols = max(len(selected) if comparison is None else len(comparison["results"]), 4)
ui.section("Reference", source)
ui.grid(
    [
        ui.viewport(base, f"Input · {name}", "input", "256 × 256 px", {"tl": name}),
        ui.viewport(
            overlay(base, truth, color=ui.RGB["amber"]),
            "Expert annotation",
            "truth",
            "ground truth",
            {"tl": f"{int(truth.sum()):,} px²"},
        ),
    ],
    cols,
)
if comparison is None:
    ui.note("info", "No comparison yet", "Choose checkpoints, then run the comparison.")
    st.stop()

done = [r for r in comparison["results"] if "pred" in r]
for r in comparison["results"]:
    if "error" in r:
        ui.note("error", f"{r['ckpt']['arch']} seed {r['ckpt']['seed']} failed", r["error"])
if not done:
    st.stop()

measured = []
for r in done:
    pred = services.at_threshold(r["pred"], threshold)
    measured.append((r, pred, measure_mask(pred.mask), compare_masks(pred.mask, truth)))

ui.section("Predictions", f"p > {threshold:.2f}")
ui.grid(
    [
        ui.viewport(
            overlay(base, pred.mask, color=ui.RGB["teal"]),
            f"{r['ckpt']['arch']} · seed {r['ckpt']['seed']}",
            "pred",
            f"ep {pred.provenance['epoch']}",
            {"tl": f"{m['foreground']['area_px']:,} px²", "br": f"Dice {cmp['dice']:.3f}"},
        )
        for r, pred, m, cmp in measured
    ],
    cols,
)
ui.section("Agreement with annotation")
ui.grid(
    [
        ui.viewport(
            agreement_overlay(
                base, pred.mask, truth, colors=(ui.RGB["teal"], ui.RGB["coral"], ui.RGB["violet"])
            ),
            f"{r['ckpt']['arch']} · TP FP FN",
            "error",
            f"IoU {cmp['iou']:.3f}",
            {"tl": f"Δ area {cmp['area_difference_px']:+,} px²"},
        )
        for r, pred, m, cmp in measured
    ],
    cols,
)
ui.legend(
    [
        ("true positive", ui.TEAL),
        ("false positive", ui.CORAL),
        ("false negative", ui.VIOLET),
        ("annotation", ui.AMBER),
    ]
)
if any(pred.attention for _, pred, _, _ in measured):
    ui.section("Attention gates", "finest gate (256 px); visualises weighting, not reasoning")
    ui.grid(
        [
            ui.viewport(
                attention_overlay(base, pred.attention[0]) if pred.attention else None,
                f"{r['ckpt']['arch']} · α 256 px",
                "attn",
                empty="No attention gates in this architecture"
                if not ARCHITECTURES[r["ckpt"]["arch"]].attention_gates
                else "Not computed",
            )
            for r, pred, _, _ in measured
        ],
        cols,
    )

ui.section("Measurements", "this slice only")
ui.table(
    [
        "Model",
        "Seed · epoch",
        "Checkpoint",
        "Parameters",
        "Latency ms",
        "Area px²",
        "Dice",
        "IoU",
        "Centroid dist. px",
        "Regions",
        "Classifier p",
        "Val pDice (training)",
    ],
    [
        [
            r["ckpt"]["arch"],
            f"{r['ckpt']['seed']} · {pred.provenance['epoch']}",
            services.checkpoint_kind(r["ckpt"]),
            ui.fmt(r["params"]),
            ui.fmt(r["ms"], 1),
            ui.fmt(m["foreground"]["area_px"]),
            ui.fmt(cmp["dice"], 4),
            ui.fmt(cmp["iou"], 4),
            ui.fmt(cmp["centroid_distance_px"], 1),
            ui.fmt(m["n_components"]),
            ui.fmt(pred.cls_probability, 3),
            ui.fmt(r["ckpt"]["best_patient_dice"], 4),
        ]
        for r, pred, m, cmp in measured
    ],
    numeric={3, 4, 5, 6, 7, 8, 9, 10, 11},
    highlight={
        i for i, (r, *_) in enumerate(measured) if r["ckpt"]["arch"] == services.DEFAULT_ARCH
    },
)
st.caption(
    "Latency is CPU wall-clock time on this machine for one slice. Classifier p is the raw A5 "
    "slice-level output (— for models without a classifier). Val pDice is the checkpoint's "
    "patient-level validation Dice from training, independent of this slice. Highlighted: the "
    "default architecture (A2)."
)
