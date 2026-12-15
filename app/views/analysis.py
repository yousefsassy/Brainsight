"""Session-local, single-slice analysis and grounded reporting."""

import hashlib

import inputs
import services
import streamlit as st
import ui
from PIL import Image

state = st.session_state


def upload():
    file = st.file_uploader(
        "Upload MRI",
        type=["tif", "tiff", "png", "jpg", "jpeg", "pdf"],
        label_visibility="collapsed",
    )
    st.caption("256 × 256 · 8-bit TIFF or lossless PNG · Pre-contrast / FLAIR / post-contrast")
    if not file:
        return None
    data = file.getvalue()
    suffix = file.name.lower().split(".")[-1]
    if suffix == "pdf":
        st.info(
            "Preview only. Reports and screenshots cannot establish the three MRI sequences. "
            "Upload the original slice for analysis."
        )
        preview = inputs.pdf_preview(data)
        if preview:
            st.image(preview, caption="Page 1 · Preview only")
        else:
            st.caption("Page preview unavailable.")
        return None
    if suffix in {"jpg", "jpeg"}:
        st.warning(
            "JPEG compression can alter MRI channels. Use the original TIFF or lossless PNG."
        )
        return None
    try:
        image = inputs.read_slice(data)
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        TypeError,
        OverflowError,
        KeyError,
        EOFError,
    ):
        st.warning(
            "Use a single 256 × 256 three-channel 8-bit MRI slice. "
            "Grayscale, damaged files and ordinary photographs are unsupported."
        )
        return None
    from brainsight.inference import input_warnings

    for warning in input_warnings(image):
        st.warning(warning)
    valid = st.checkbox(
        "I confirm these channels preserve the original LGG MRI sequence order.",
        key="confirm_" + hashlib.sha256(data).hexdigest(),
    )
    return image if valid else None


def demo():
    try:
        df = services.examples()
        if not df.empty:
            patients = sorted(df.patient_id.unique())
            number = st.selectbox(
                "Validation patient",
                range(1, len(patients) + 1),
                format_func=lambda n: f"Patient {n:02}",
                key="validation_patient",
            )
            patient_id = patients[number - 1]
            rows = df[df.patient_id == patient_id].set_index("slice_index").sort_index()
            slices = rows.index.tolist()
            selected = st.selectbox(
                "MRI slice",
                slices,
                index=slices.index(rows.annotated_px.idxmax()),
                format_func=lambda n: f"Slice {n}",
                key=f"validation_slice_{number}",
            )
            with st.expander("Dataset details"):
                st.caption("Validation patient ID")
                st.code(patient_id, language=None)
                st.caption(f"{len(slices)} available slices · Default chosen by annotation area")
            row = rows.loc[selected]
            return services.example(row.image_path, row.mask_path)[0], (patient_id, selected)
    except (OSError, ValueError, RuntimeError, KeyError):
        pass
    st.info("No local validation slices found. Upload an MRI or install the pinned LGG dataset.")
    return None, None


def report_panel(findings):
    from brainsight.reporting import generate_report

    with st.container(border=True, key="report_panel"):
        st.subheader("Segmentation report")
        if "report" not in state:
            st.caption(
                "Generate a summary from the measured findings. Only structured values "
                "are shared with the local language model."
            )
            if st.button("Generate Report", icon=":material/description:"):
                with st.spinner("Preparing and checking the report…"):
                    provider, _ = services.local_llm()
                    state.report = generate_report(findings, provider, use_llm=provider is not None)
                st.rerun()
        if "report" in state:
            report = state.report
            if report.mode == "llm":
                st.caption(f"Validated narrative · {report.llm}")
            else:
                reason = (
                    "validation failed" if report.validation_errors else "local model unavailable"
                )
                st.caption(f"Deterministic fallback · {reason}")
            st.write("**Impression**")
            st.text(report.narrative["impression"])
            st.write("**Findings**")
            st.text(report.narrative["findings_text"])
            with st.expander("Measurements and limitations"):
                fg = findings["measurements"]["foreground"]
                st.write(
                    f"Segmented area **{fg['area_px']:,} px²** · "
                    f"Coverage **{fg['percent_of_image']:.2f}%**"
                )
                for limitation in findings["limitations"]:
                    st.write(limitation)
            st.download_button(
                "Download Report",
                report.text,
                "brainsight-report.md",
                mime="text/markdown",
                icon=":material/download:",
            )


st.title("MRI Analyzer")
st.caption("Segment FLAIR abnormalities on a single brain MRI slice.")
left, right = st.columns([0.36, 0.64], gap="medium")
with left, st.container(border=True, key="input_panel"):
    st.subheader("Scan input")
    source = st.segmented_control(
        "Source",
        ["Upload MRI", "Demo images"],
        default="Upload MRI",
        label_visibility="collapsed",
        width="stretch",
    )
    if source == "Demo images":
        image, selection = demo()
    else:
        image, selection = upload(), None
    arch = st.selectbox(
        "Segmentation model",
        list(ui.MODELS),
        index=list(ui.MODELS).index(services.DEFAULT_ARCH),
        format_func=lambda a: f"{a}  ·  {ui.MODELS[a]}",
    )
    run = st.button(
        "Analyze MRI",
        type="primary",
        disabled=image is None,
        width="stretch",
        icon=":material/center_focus_strong:",
    )

identity = (
    (source, selection, arch, hashlib.sha256(image.tobytes()).digest())
    if image is not None
    else None
)
if identity != state.get("identity") or run:
    state.pop("analysis", None)
    state.pop("report", None)
    state.identity = identity

if image is not None:
    from brainsight.quantification import flair, mask_image, overlay
    from brainsight.reporting import build_findings

with right:
    if run and image is not None:
        with st.spinner(f"Verifying weights and running {arch}…"):
            try:
                row = services.verified_checkpoint(arch)
                if not row:
                    raise ValueError("Selected model missing from the verified bundle.")
                pred, ms = services.infer(services.load(row), image, attention=False)
                state.analysis = (pred, ms, build_findings(pred))
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                st.error(f"Analysis unavailable. {exc}")
    if "analysis" not in state:
        with st.container(border=True, key="preview_panel"):
            st.subheader("Scan preview")
            if image is None:
                st.html(
                    '<div class="empty"><div class="target">⊕</div>'
                    "<strong>Waiting for a scan</strong>"
                    "<span>Upload a compatible slice or choose a demo image.</span></div>"
                )
            else:
                st.html(
                    f'<div class="empty"><img alt="FLAIR preview" '
                    f'src="{ui.data_uri(flair(image))}"><span>Original MRI · FLAIR</span></div>'
                )
    else:
        pred, ms, findings = state.analysis
        m = findings["measurements"]
        fg = m["foreground"]
        with st.container(border=True, key="result_panel"):
            st.subheader("Segmentation results")
            tiles = [
                ("Original MRI", flair(image)),
                ("Predicted mask", mask_image(pred.mask)),
                ("Overlay", overlay(image, pred.mask, color=(228, 122, 255), alpha=0.65)),
            ]
            st.html(
                '<div class="scans">'
                + "".join(
                    f'<figure><img alt="{name}" src="{ui.data_uri(array)}">'
                    f"<figcaption>{name}</figcaption></figure>"
                    for name, array in tiles
                )
                + "</div>"
            )
            presence = "Predicted" if fg["area_px"] else "None predicted"
            stats = [
                ("FLAIR abnormality", presence),
                ("Area", f"{fg['area_px']:,} px²"),
                ("Coverage", f"{fg['percent_of_image']:.2f}%"),
                ("Regions", m["n_components"]),
                ("Model", arch),
                ("Inference", f"{ms:.0f} ms"),
            ]
            st.html(
                '<div class="stats">'
                + "".join(f"<div>{label}<strong>{value}</strong></div>" for label, value in stats)
                + "</div>"
            )
            if pred.cls_probability is not None:
                same = findings["agreement"]["state"] != "disagreement"
                st.write(
                    f"Classification probability (uncalibrated) **{pred.cls_probability:.1%}** · "
                    f"{'Agrees' if same else 'Disagrees'} with segmentation"
                )
            if findings["warnings"]:
                with st.expander("Interpretation notes"):
                    for note in findings["warnings"]:
                        st.write(note)
        report_panel(findings)
