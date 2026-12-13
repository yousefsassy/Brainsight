"""Page 2: segment one slice with a chosen checkpoint, inspect maps and pixel measurements."""

from __future__ import annotations

import services
import streamlit as st
import ui

from brainsight.inference import CHANNELS, FLAIR, read_mri_tiff
from brainsight.models import ARCHITECTURES
from brainsight.quantification import (
    agreement_overlay,
    attention_overlay,
    boundary,
    boxes_and_centroids,
    compare_masks,
    heatmap,
    mask_image,
    measure_mask,
    overlay,
)
from brainsight.reporting import build_findings

BOX_RGB = (150, 170, 192)

ui.page_header(
    "02 · MRI Analysis",
    "Segment a slice",
    "Run a trained checkpoint on a validation slice or an uploaded LGG TIFF. Predictions are "
    "segmented FLAIR abnormalities; probabilities are raw model outputs, not clinical confidence.",
    ui.chip("validation data only", "info") + ui.chip("pixels, no physical units", "locked"),
)

ctrl, view = st.columns([0.95, 3.05], gap="medium")
image = truth = source_name = input_id = None

with ctrl:
    ui.section("Input")
    source = st.segmented_control(
        "Source", ["Validation slice", "Upload TIFF"], default="Validation slice", key="an_source"
    )
    if source == "Upload TIFF":
        upload = st.file_uploader(
            "LGG TIFF · pre-contrast, FLAIR, post-contrast", type=["tif", "tiff"], key="an_upload"
        )
        if upload is not None:
            try:
                image = read_mri_tiff(upload)
            except Exception as exc:  # unsupported format, size, mode or a corrupt file
                ui.note("error", "File not accepted", str(exc))
            else:
                source_name, input_id = upload.name, ("upload", upload.name, upload.size)
        st.caption("Uploaded files have no annotation; agreement metrics need a validation slice.")
    else:
        try:
            picked = services.pick_example("an")
        except Exception as exc:
            ui.note(
                "error",
                "Validation slices unavailable",
                f"{type(exc).__name__}: {exc}. Download and verify the dataset first "
                "(scripts/prepare_data.py).",
            )
        else:
            if picked is None:
                ui.note("info", "No slice matches the filter")
            else:
                row, image, truth = picked
                source_name = f"{row['patient_id']}_{row['slice_index']}.tif"
                input_id = ("validation", row["image_path"])

    ui.section("Model")
    include_all = st.toggle("Include development and incomplete checkpoints", key="an_all")
    rows = {r["run_dir"]: r for r in services.checkpoints(include_all)}
    ckpt = None
    if not rows:
        ui.note(
            "info",
            "No loadable checkpoint",
            "Completed M5 runs appear here automatically. Running runs are not offered: their "
            "best.pt may still change.",
        )
    else:
        archs = sorted({r["arch"] for r in rows.values()})
        arch = st.selectbox(
            "Architecture", archs, format_func=lambda a: f"{a} · {ARCHITECTURES[a].name}"
        )
        options = [k for k, r in rows.items() if r["arch"] == arch]
        ckpt = rows[
            st.selectbox(
                "Checkpoint", options, format_func=lambda k: services.checkpoint_label(rows[k])
            )
        ]
        if ckpt["development"] or ckpt["status"] != "completed":
            ui.note(
                "warn",
                f"{services.checkpoint_kind(ckpt).capitalize()} checkpoint",
                f"variant {ckpt['variant']}, run status {ckpt['status']}: not a final M5 result.",
            )
        gpu_ok, gpu_note = services.gpu_status()
        device = "cpu"
        if gpu_ok:
            device = st.radio(
                "Device",
                ["cpu", "cuda"],
                format_func=lambda d: "CPU" if d == "cpu" else f"GPU · {gpu_note}",
                horizontal=True,
            )
        else:
            st.caption(f"Device: CPU (GPU {gpu_note})")
        has_gates = ARCHITECTURES[arch].attention_gates
        attention = st.toggle("Compute attention maps", disabled=not has_gates, key="an_attn")
        attention = attention and has_gates

    run = st.button(
        "Run segmentation",
        type="primary",
        disabled=image is None or ckpt is None,
        icon=":material/play_arrow:",
    )
    if run:
        with st.spinner(f"Inference on {device.upper()} …"):
            try:
                loaded = services.load(ckpt, device)
                pred, ms = services.infer(loaded, image, attention)
            except Exception as exc:  # incompatible checkpoint, missing file, device error
                ui.note("error", "Inference failed", f"{type(exc).__name__}: {exc}")
            else:
                st.session_state["analysis"] = {
                    "id": (input_id, ckpt["run_dir"], device, attention),
                    "pred": pred,
                    "ms": ms,
                    "device": device,
                    "source": source_name,
                    "truth": truth,
                    "threshold": 0.5,
                }
                st.session_state.pop("report", None)

    ui.section("Display")
    seq = st.segmented_control(
        "Sequence", [0, 1, 2], format_func=CHANNELS.__getitem__, default=FLAIR, key="an_seq"
    )
    seq = FLAIR if seq is None else seq
    threshold = st.slider("Mask threshold · p >", 0.05, 0.95, 0.5, 0.05, key="an_thr")
    show_truth = st.toggle(
        "Show expert annotation", disabled=truth is None, key="an_truth", help="Validation only"
    )

analysis = st.session_state.get("analysis")
with view:
    if analysis is None:
        ui.section("Viewer", "no result yet")
        name = CHANNELS[seq]
        tiles = [
            ui.viewport(
                None if image is None else ui.sequence_view(image, seq),
                f"Input · {name}",
                "input",
                "256×256 px",
                {"tl": f"{name}\nchannel {seq}", "br": source_name or ""},
                empty="Select a validation slice or upload a TIFF",
            ),
            ui.viewport(None, "Probability", "prob", empty="Run segmentation"),
            ui.viewport(None, "Predicted mask", "pred", empty="Run segmentation"),
            ui.viewport(
                None
                if not (show_truth and truth is not None)
                else overlay(ui.sequence_view(image, seq), truth, color=ui.RGB["amber"]),
                "Expert annotation",
                "truth",
                "ground truth",
                {"tl": f"{int(truth.sum()):,} px²" if truth is not None else ""},
                empty="Toggle 'Show expert annotation'",
            ),
        ]
        ui.grid(tiles, 4)
        st.stop()

    pred = services.at_threshold(analysis["pred"], threshold)
    analysis["threshold"] = pred.threshold
    stale = analysis["id"][:1] != (input_id,) or (ckpt and analysis["id"][1] != ckpt["run_dir"])
    if stale:
        ui.note(
            "warn",
            "Showing the previous result",
            f"{analysis['source']} — the selected input or checkpoint has changed. "
            "Run segmentation again to update.",
        )
    m = measure_mask(pred.mask)
    fg = m["foreground"]
    prov = pred.provenance
    base = ui.sequence_view(pred.image, seq)
    name = CHANNELS[seq]
    ident = f"{prov['arch']} s{prov['seed']} e{prov['epoch']}"
    truth = analysis["truth"]

    geometry = boxes_and_centroids(base, m, color=BOX_RGB)
    geometry[boundary(pred.mask)] = ui.RGB["teal"]
    bbox = fg["bounding_box"]
    tiles = [
        ui.viewport(
            base,
            f"Input · {name}",
            "input",
            "256×256 px",
            {"tl": f"{name}\nchannel {seq}", "bl": analysis["source"] or "", "br": ident},
        ),
        ui.viewport(
            heatmap(pred.probability),
            "Probability",
            "prob",
            "raw · uncalibrated",
            {"tl": f"max p {pred.probability.max():.3f}", "br": ident},
        ),
        ui.viewport(
            mask_image(pred.mask),
            "Predicted mask",
            "pred",
            f"p > {pred.threshold:.2f}",
            {"tl": f"{fg['area_px']:,} px²\n{fg['percent_of_image']:.2f} % of image", "br": ident},
        ),
        ui.viewport(
            overlay(base, pred.mask, color=ui.RGB["teal"]),
            "Prediction overlay",
            "pred",
            name,
            {"tl": f"{m['n_components']} region(s)", "br": ident},
        ),
        ui.viewport(
            geometry,
            "Contour · box · centroid",
            "pred",
            "image coordinates",
            {
                "tl": f"bbox {bbox['width']}×{bbox['height']} px" if bbox else "empty mask",
                "bl": f"centroid x {fg['centroid']['x']:.1f}  y {fg['centroid']['y']:.1f}"
                if fg["centroid"]
                else "",
            },
        ),
    ]
    agreement = None
    if truth is not None and show_truth:
        agreement = compare_masks(pred.mask, truth)
        tiles.append(
            ui.viewport(
                overlay(base, truth, color=ui.RGB["amber"]),
                "Expert annotation",
                "truth",
                "ground truth",
                {"tl": f"{agreement['area_truth_px']:,} px²", "br": "validation"},
            )
        )
        tiles.append(
            ui.viewport(
                agreement_overlay(
                    base,
                    pred.mask,
                    truth,
                    colors=(ui.RGB["teal"], ui.RGB["coral"], ui.RGB["violet"]),
                ),
                "Prediction vs annotation",
                "error",
                "TP · FP · FN",
                {"tl": f"Dice {agreement['dice']:.3f}\nIoU {agreement['iou']:.3f}", "br": ident},
            )
        )
    if pred.attention:
        scales = {a.shape[0]: a for a in pred.attention}
        level = st.segmented_control(
            "Attention gate", list(scales), format_func=lambda s: f"{s} px", default=max(scales)
        )
        a = scales[level or max(scales)]
        tiles.append(
            ui.viewport(
                attention_overlay(base, a),
                f"Attention α · {a.shape[0]} px",
                "attn",
                "model weighting",
                {"tl": f"α range {a.min():.2f}–{a.max():.2f}", "br": ident},
            )
        )
    ui.section("Viewer", f"{ident} · {analysis['device'].upper()}")
    ui.grid(tiles, 4)
    legend = [("prediction", ui.TEAL), ("bounding box", "#96aac0"), ("centroid", "#ffd200")]
    if agreement:
        legend += [
            ("annotation", ui.AMBER),
            ("false positive", ui.CORAL),
            ("false negative", ui.VIOLET),
        ]
    ui.legend(legend)

    findings = build_findings(pred, m, source_name=analysis["source"])
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        ui.section("Segmentation measurements")
        ui.readouts(
            [
                ("Segmented area", ui.fmt(fg["area_px"]), "px²"),
                ("Image coverage", ui.fmt(fg["percent_of_image"], 3), "% of image"),
                ("Bounding box", f"{bbox['width']} × {bbox['height']}" if bbox else "—", "px"),
                (
                    "Centroid (x, y)",
                    f"{fg['centroid']['x']:.1f}, {fg['centroid']['y']:.1f}"
                    if fg["centroid"]
                    else "—",
                    "px",
                ),
                ("Perimeter", ui.fmt(fg["perimeter_px"], 1), "px"),
                ("Equivalent diameter", ui.fmt(fg["equivalent_diameter_px"], 1), "px"),
                ("Circularity 4πA/P²", ui.fmt(fg["circularity"], 3), ""),
                ("Connected components", ui.fmt(m["n_components"]), f"{m['connectivity']}-conn."),
                ("Touches image border", ui.fmt(fg["touches_image_border"]), ""),
            ]
        )
    with c2:
        ui.section("Model output")
        p = findings["prediction"]
        rows_out = [
            (
                "Slice-level presence",
                "present" if p["abnormality_present"] else "none",
                "from mask",
            ),
            ("Max probability", ui.fmt(p["max_probability"], 3), "raw"),
            ("Mean probability in mask", ui.fmt(p["mean_probability_in_mask"], 3), "raw"),
            ("Threshold", f"{pred.threshold:.2f}", "p >"),
            ("Latency", ui.fmt(analysis["ms"], 1), f"ms · {analysis['device']}"),
        ]
        agree = findings["agreement"]
        if agree["classification_probability"] is not None:
            rows_out += [
                ("Classifier probability", ui.fmt(agree["classification_probability"], 3), "raw"),
                (
                    "Classifier decision",
                    "positive" if agree["classification_positive"] else "negative",
                    f"≥ {agree['classification_threshold']:.2f}",
                ),
                ("Agreement", agree["state"].replace("_", " "), "A5"),
            ]
        ui.readouts(rows_out)
        if agree["state"] == "disagreement":
            ui.note(
                "warn",
                "Classifier and segmentation disagree",
                "The segmentation is shown unchanged; the classifier never suppresses it.",
            )
    with c3:
        ui.section("Against expert annotation")
        if truth is None:
            ui.note("info", "No annotation", "Available for validation slices only.")
        elif agreement is None:
            ui.note("info", "Annotation hidden", "Toggle 'Show expert annotation' to compare.")
        else:
            ui.readouts(
                [
                    ("Dice", ui.fmt(agreement["dice"], 4), ""),
                    ("IoU", ui.fmt(agreement["iou"], 4), ""),
                    ("Annotated area", ui.fmt(agreement["area_truth_px"]), "px²"),
                    (
                        "Area difference",
                        ui.fmt(agreement["area_difference_px"]),
                        "px² (pred − ann.)",
                    ),
                    ("Centroid distance", ui.fmt(agreement["centroid_distance_px"], 1), "px"),
                    (
                        "Components pred / ann.",
                        f"{agreement['n_components_pred']} / {agreement['n_components_truth']}",
                        "",
                    ),
                ]
            )
        ui.section("Provenance")
        ui.readouts(
            [
                ("Experiment", prov["experiment"] or "—", ""),
                ("Checkpoint", f"{prov['checkpoint_file']} · epoch {prov['epoch']}", ""),
                ("Val patient Dice", ui.fmt(prov["validation_patient_dice"], 4), "training"),
                (
                    "Commit",
                    (prov["git_commit"] or "—")[:10] + (" (dirty)" if prov["git_dirty"] else ""),
                    "",
                ),
                ("SHA-256", prov["checkpoint_sha256"][:16] + "…", ""),
            ]
        )

    if m["n_components"]:
        ui.section("Connected components", "8-connected, largest first, pixel units")
        ui.table(
            [
                "#",
                "Area px²",
                "% image",
                "Bounding box px",
                "Centroid (x, y)",
                "Perimeter px",
                "Eq. diam. px",
            ],
            [
                [
                    i + 1,
                    ui.fmt(c["area_px"]),
                    ui.fmt(c["percent_of_image"], 3),
                    f"{c['bounding_box']['width']} × {c['bounding_box']['height']}",
                    f"{c['centroid']['x']:.1f}, {c['centroid']['y']:.1f}",
                    ui.fmt(c["perimeter_px"], 1),
                    ui.fmt(c["equivalent_diameter_px"], 1),
                ]
                for i, c in enumerate(m["components"][:10])
            ],
            numeric={0, 1, 2, 3, 4, 5, 6},
        )
    for warning in findings["warnings"]:
        ui.note("warn", "Note", warning)
    st.page_link(
        "views/report.py", label="Create a report from this result", icon=":material/description:"
    )
