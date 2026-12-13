"""Page 5: structured findings and reports built from the current MRI Analysis result."""

from __future__ import annotations

import re

import services
import streamlit as st
import ui

from brainsight.quantification import mask_image, measure_mask, overlay
from brainsight.reporting import build_findings, findings_json, generate_report

ui.page_header(
    "05 · Reporting",
    "Structured findings and report",
    "Every statement and number in a report comes from the structured findings. The template "
    "report is deterministic and works offline; a local LLM may only rephrase it, and its text is "
    "checked against the findings before use.",
    ui.chip("not a diagnosis", "warn") + ui.chip("offline by default", "ok"),
)

analysis = st.session_state.get("analysis")
if analysis is None:
    ui.note(
        "info",
        "No analysis result",
        "Run a segmentation on the MRI Analysis page first; the report is built from that result.",
    )
    st.page_link("views/analysis.py", label="Open MRI Analysis", icon=":material/biotech:")
    st.stop()

pred = services.at_threshold(analysis["pred"], analysis["threshold"])
prov = pred.provenance
active = services.training_active()
provider, provider_problem = services.local_llm()
llm_block = "disabled while training is active" if active else provider_problem
current_findings = build_findings(pred, measure_mask(pred.mask), source_name=analysis["source"])

left, right = st.columns([1, 1.7], gap="large")
with left:
    ui.section("Source")
    ui.readouts(
        [
            ("Input", analysis["source"] or "—", ""),
            ("Model", f"{prov['arch']} · seed {prov['seed']} · epoch {prov['epoch']}", ""),
            ("Checkpoint", "development" if prov["development_checkpoint"] else "M5 main", ""),
            ("Threshold", f"{pred.threshold:.2f}", "p >"),
        ]
    )
    ui.section("Report engine")
    model_name = provider.model if provider else "LLM"
    engine = st.radio(
        "Engine",
        ["template", "llm"],
        format_func=lambda e: (
            "Template · deterministic, offline"
            if e == "template"
            else f"Local LLM · {model_name} (Ollama)"
        ),
        key="rep_engine",
    )
    if engine == "llm":
        if llm_block:
            ui.note("warn", "Local LLM unavailable", llm_block)
        else:
            st.caption(
                f"Sends the findings (numbers only: no image, file name or patient ID) to "
                f"{provider.describe()}. The app does not start Ollama; if it is not running, the "
                "template is used and the reason is shown."
            )
    generate = st.button(
        "Generate report",
        type="primary",
        icon=":material/description:",
        disabled=engine == "llm" and bool(llm_block),
    )
    if generate:
        findings = current_findings
        # re-checked at click time: never call the LLM while training runs
        use_llm = engine == "llm" and provider is not None and not services.training_active()
        with st.spinner("Generating …" if not use_llm else f"Waiting for {model_name} …"):
            report = (
                generate_report(findings, provider=provider)
                if use_llm
                else generate_report(findings, use_llm=False)
            )
        st.session_state["report"] = {"for": analysis["id"], "findings": findings, "report": report}

    stored = st.session_state.get("report")
    if stored and stored["for"] != analysis["id"]:
        stored = None  # built for an earlier analysis

    shown = current_findings if stored is None else stored["findings"]
    ui.section("Structured findings", f"schema {shown['schema_version']}")
    fg = shown["measurements"]["foreground"]
    ui.readouts(
        [
            ("Abnormality present", ui.fmt(shown["prediction"]["abnormality_present"]), "slice"),
            ("Area", ui.fmt(fg["area_px"]), "px²"),
            ("Coverage", ui.fmt(fg["percent_of_image"], 3), "% of image"),
            ("Regions", ui.fmt(shown["measurements"]["n_components"]), ""),
            ("Agreement", shown["agreement"]["state"].replace("_", " "), ""),
            ("Warnings", str(len(shown["warnings"])), ""),
        ]
    )
    with st.expander("Full findings JSON"):
        st.json(shown, expanded=False)

with right:
    if stored is None:
        ui.section("Report")
        ui.note("info", "No report generated", "Choose an engine and generate a report.")
        st.stop()
    report, findings = stored["report"], stored["findings"]
    source = (
        ui.chip(f"LLM narrative · {report.llm}", "info")
        if report.mode == "llm"
        else ui.chip("template · deterministic", "ok")
    )
    ui.section("Report")
    st.html(f'<div style="display:flex;gap:6px;margin-bottom:8px">{source}</div>')
    if report.fallback_reason:
        detail = report.fallback_reason
        if report.validation_errors:
            detail += ": " + "; ".join(report.validation_errors[:5])
        ui.note("warn", "LLM narrative not used — template report shown", detail)
    if findings["prediction"]["threshold"] != pred.threshold:
        ui.note(
            "warn", "Threshold changed since generation", "Generate the report again to update it."
        )
    ui.note(
        "warn",
        "Research output",
        "Not a clinically validated diagnosis. Measurements are in pixels; probabilities are raw "
        "model outputs.",
    )
    with st.container(border=True, key="report_doc"):
        st.markdown(report.text)

    exported = services.at_threshold(analysis["pred"], findings["prediction"]["threshold"])
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", (analysis["source"] or "slice").rsplit(".", 1)[0])
    stem = f"{stem}_{prov['arch']}_s{prov['seed']}"
    ui.section("Export", "outputs are patient-derived: keep them out of Git")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Findings JSON", findings_json(findings), f"{stem}_findings.json", "application/json"
    )
    d2.download_button("Report text", report.text, f"{stem}_report.md", "text/markdown")
    d3.download_button(
        "Mask PNG", ui.png_bytes(mask_image(exported.mask)), f"{stem}_mask.png", "image/png"
    )
    d4.download_button(
        "Overlay PNG",
        ui.png_bytes(overlay(exported.image, exported.mask, color=ui.RGB["teal"])),
        f"{stem}_overlay.png",
        "image/png",
    )
