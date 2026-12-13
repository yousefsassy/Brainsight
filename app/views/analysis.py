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
TP_FP_FN = (ui.RGB["teal"], ui.RGB["coral"], ui.RGB["violet"])

ui.page_header(
    "02 · MRI Analysis",
    "Segment a slice",
    "Run a trained checkpoint on a validation slice or an uploaded LGG TIFF. Predictions are "
    "segmented FLAIR abnormalities; probabilities are raw model outputs, not clinical confidence.",
    ui.chip("validation data only", "info") + ui.chip("pixels, no physical units", "locked"),
)

ctrl, view = st.columns([1, 3.3], gap="large")
image = truth = source_name = input_id = ckpt = None
device, attention = "cpu", False

with ctrl:
    ui.section("Input")
    source = st.segmented_control(
        "Source",
        ["Validation slice", "Upload TIFF"],
        default="Validation slice",
        key="an_source",
        width="stretch",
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
        st.caption("Uploads carry no annotation: agreement metrics need a validation slice.")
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
    # the toggle is drawn below the selectors; its value from the previous run applies here
    rows = {r["run_dir"]: r for r in services.checkpoints(st.session_state.get("an_all", False))}
    if not rows:
        ui.note(
            "info",
            "No loadable checkpoint",
            "Completed M5 runs appear here automatically (runs/ or BRAINSIGHT_RUNS_DIR). Running "
            "runs are not offered: their best.pt may still change.",
        )
    else:
        archs = sorted({r["arch"] for r in rows.values()})
        start = archs.index(services.DEFAULT_ARCH) if services.DEFAULT_ARCH in archs else 0
        arch = st.selectbox(
            "Architecture",
            archs,
            index=start,
            format_func=lambda a: f"{a} · {ARCHITECTURES[a].name}",
            key="an_arch",
        )
        options = [k for k, r in rows.items() if r["arch"] == arch]
        best = services.best_checkpoint([rows[k] for k in options], arch)
        ckpt = rows[
            st.selectbox(
                "Checkpoint",
                options,
                index=options.index(best["run_dir"]),
                format_func=lambda k: services.checkpoint_label(rows[k], arch=False),
                help="Preselected: the seed with the highest validation patient Dice.",
            )
        ]
        if ckpt["development"] or ckpt["status"] != "completed":
            ui.note(
                "warn",
                f"{services.checkpoint_kind(ckpt).capitalize()} checkpoint",
                f"variant {ckpt['variant']}, run status {ckpt['status']}: not a final M5 result.",
            )
        gpu_ok, gpu_note = services.gpu_status()
        if gpu_ok:
            device = (
                st.segmented_control(
                    "Device",
                    ["cpu", "cuda"],
                    default="cpu",
                    format_func=lambda d: "CPU" if d == "cpu" else "GPU",
                    help=f"GPU: {gpu_note}",
                    key="an_device",
                    width="stretch",
                )
                or "cpu"
            )
        else:
            st.caption(f"Device: CPU (GPU {gpu_note})")
        has_gates = ARCHITECTURES[arch].attention_gates
        attention = st.toggle(
            "Attention maps",
            value=True,
            disabled=not has_gates,
            key="an_attn",
            help="A2, A4 and A5 have attention gates",
        )
        attention = attention and has_gates

    run = st.button(
        "Run segmentation",
        type="primary",
        disabled=image is None or ckpt is None,
        icon=":material/play_arrow:",
        width="stretch",
    )
    st.toggle("Development checkpoints", key="an_all", help="Pilot and smoke-test runs")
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

analysis = st.session_state.get("analysis")
with view:
    # display toolbar: changes the rendering only, never re-runs the model
    t1, t2, t3, t4 = st.columns([1.35, 1.45, 1.05, 1.15], gap="medium", vertical_alignment="bottom")
    seq = t1.segmented_control(
        "Sequence",
        [0, 1, 2],
        format_func=ui.SEQ_SHORT.__getitem__,
        default=FLAIR,
        key="an_seq",
        width="stretch",
    )
    seq = FLAIR if seq is None else seq
    threshold = t2.slider("Mask threshold · p >", 0.05, 0.95, 0.5, 0.05, key="an_thr")
    shown_truth = truth if analysis is None else analysis["truth"]
    show_truth = t3.toggle(
        "Annotation",
        disabled=shown_truth is None,
        key="an_truth",
        help="Validation slices only",
    )
    name = CHANNELS[seq]

    if analysis is None:
        ui.section("Viewer", source_name or "no input")
        base = None if image is None else ui.sequence_view(image, seq)
        tiles = [
            ui.viewport(
                base,
                f"Input · {name}",
                "input",
                "256 × 256 px",
                {"tl": name},
                empty="Select a validation slice or upload a TIFF",
            ),
            ui.viewport(None, "Probability", "prob", empty="Run segmentation"),
            ui.viewport(None, "Predicted mask", "pred", empty="Run segmentation"),
            ui.viewport(
                overlay(base, truth, color=ui.RGB["amber"])
                if show_truth and truth is not None
                else None,
                "Expert annotation",
                "truth",
                empty="Toggle 'Annotation'" if truth is not None else "Not available",
            ),
            ui.viewport(None, "Prediction vs annotation", "error", empty="Run segmentation"),
        ]
        ui.grid(tiles, 4, hero=True)
        st.stop()

    pred = services.at_threshold(analysis["pred"], threshold)
    analysis["threshold"] = pred.threshold
    truth = analysis["truth"]
    stale = analysis["id"][0] != input_id or (ckpt and analysis["id"][1] != ckpt["run_dir"])
    m = measure_mask(pred.mask)
    fg = m["foreground"]
    prov = pred.provenance
    base = ui.sequence_view(pred.image, seq)
    ident = f"{prov['arch']} s{prov['seed']} e{prov['epoch']}"
    bbox = fg["bounding_box"]
    agreement = compare_masks(pred.mask, truth) if truth is not None and show_truth else None
    level = None
    if pred.attention:
        scales = {a.shape[0]: a for a in pred.attention}
        level = t4.segmented_control(
            "Attention gate",
            list(scales),
            format_func=lambda s: f"{s}",
            default=max(scales),
            key="an_gate",
            help="Gate resolution in px (256 = finest)",
            width="stretch",
        ) or max(scales)

    # primary view: prediction overlay with its outline; the annotation outline when shown
    main = overlay(base, pred.mask, color=ui.RGB["teal"], alpha=0.35)
    main[boundary(pred.mask)] = ui.RGB["teal"]
    if agreement:
        main[boundary(truth)] = ui.RGB["amber"]
    corners = {
        "tl": f"{prov['arch']} · {prov['arch_name']}\nseed {prov['seed']} · epoch {prov['epoch']}",
        "tr": f"{name}\np > {pred.threshold:.2f}",
        "bl": f"{fg['area_px']:,} px² · {m['n_components']} region(s)",
    }
    if agreement:
        corners["br"] = f"Dice {agreement['dice']:.3f}"
    geometry = boxes_and_centroids(base, m, color=BOX_RGB)
    geometry[boundary(pred.mask)] = ui.RGB["teal"]
    tiles = [
        ui.viewport(
            main,
            "Prediction overlay" + (" · annotation outline" if agreement else ""),
            "pred",
            f"{analysis['device'].upper()} · {analysis['ms']:.0f} ms",
            corners,
        ),
        ui.viewport(
            heatmap(pred.probability),
            "Probability",
            "prob",
            "raw",
            {"tl": f"max {pred.probability.max():.3f}"},
        ),
        ui.viewport(
            mask_image(pred.mask),
            "Predicted mask",
            "pred",
            f"p > {pred.threshold:.2f}",
            {"tl": f"{fg['area_px']:,} px²"},
        ),
        ui.viewport(
            geometry,
            "Contour · box · centroid",
            "pred",
            empty="",
            corners={"tl": f"{bbox['width']} × {bbox['height']} px" if bbox else "empty mask"},
        ),
        ui.viewport(base, f"Input · {name}", "input", "", {"tl": name}),
    ]
    if agreement:
        tiles[4:4] = [
            ui.viewport(
                overlay(base, truth, color=ui.RGB["amber"]),
                "Expert annotation",
                "truth",
                "",
                {"tl": f"{agreement['area_truth_px']:,} px²"},
            ),
            ui.viewport(
                agreement_overlay(base, pred.mask, truth, colors=TP_FP_FN),
                "TP · FP · FN",
                "error",
                "",
                {"tl": f"IoU {agreement['iou']:.3f}"},
            ),
        ]
    if level:
        a = scales[level]
        tiles.append(
            ui.viewport(
                attention_overlay(base, a),
                f"Attention α · {level} px",
                "attn",
                "",
                {"tl": f"α {a.min():.2f}–{a.max():.2f}"},
            )
        )
    ui.section("Viewer", f"{analysis['source']} · {ident}")
    if stale:
        ui.note(
            "warn",
            "Showing the previous result",
            "The selected input or checkpoint has changed. Run segmentation again to update.",
        )
    ui.grid(tiles, 4, hero=True)
    legend = [("prediction", ui.TEAL), ("bounding box", "#96aac0"), ("centroid", "#ffd200")]
    if agreement:
        legend += [
            ("annotation", ui.AMBER),
            ("false positive", ui.CORAL),
            ("false negative", ui.VIOLET),
        ]
    ui.legend(legend)

    findings = build_findings(pred, m, source_name=analysis["source"])
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        ui.section("Segmentation measurements")
        ui.readouts(
            [
                ("Segmented area", ui.fmt(fg["area_px"]), "px²"),
                ("Image coverage", ui.fmt(fg["percent_of_image"], 3), "%"),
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
                "mask",
            ),
            ("Max probability", ui.fmt(p["max_probability"], 3), "raw"),
            ("Mean probability in mask", ui.fmt(p["mean_probability_in_mask"], 3), "raw"),
            ("Threshold", f"{pred.threshold:.2f}", "p >"),
            ("Latency", ui.fmt(analysis["ms"], 1), f"ms {analysis['device']}"),
        ]
        ui.readouts(rows_out)
        agree = findings["agreement"]
        if agree["classification_probability"] is not None:
            ui.section("A5 classifier agreement")
            state = agree["state"].replace("_", " ")
            ui.readouts(
                [
                    (
                        "Classifier probability",
                        ui.fmt(agree["classification_probability"], 3),
                        "raw",
                    ),
                    (
                        "Classifier decision",
                        "positive" if agree["classification_positive"] else "negative",
                        f"≥ {agree['classification_threshold']:.2f}",
                    ),
                    (
                        "Segmentation",
                        "positive" if p["abnormality_present"] else "negative",
                        "mask",
                    ),
                    ("Agreement", state, ""),
                ]
            )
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
            ui.note("info", "Annotation hidden", "Toggle 'Annotation' above the viewer.")
        else:
            ui.readouts(
                [
                    ("Dice", ui.fmt(agreement["dice"], 4), ""),
                    ("IoU", ui.fmt(agreement["iou"], 4), ""),
                    ("Annotated area", ui.fmt(agreement["area_truth_px"]), "px²"),
                    ("Area diff. pred − ann.", ui.fmt(agreement["area_difference_px"]), "px²"),
                    ("Centroid distance", ui.fmt(agreement["centroid_distance_px"], 1), "px"),
                    (
                        "Components pred / ann.",
                        f"{agreement['n_components_pred']} / {agreement['n_components_truth']}",
                        "",
                    ),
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

    ui.section("Provenance")
    ui.strip(
        [
            ("experiment", prov["experiment"] or "—"),
            ("checkpoint", f"{prov['checkpoint_file']} · epoch {prov['epoch']}"),
            ("val patient Dice", ui.fmt(prov["validation_patient_dice"], 4)),
            (
                "commit",
                (prov["git_commit"] or "—")[:10] + (" (dirty)" if prov["git_dirty"] else ""),
            ),
            ("sha-256", prov["checkpoint_sha256"][:16] + "…"),
            ("split", prov["split_id"] or "—"),
        ]
    )
    st.page_link(
        "views/report.py", label="Create a report from this result", icon=":material/description:"
    )
