"""Page 1: project identity, objective, verified dataset facts, architectures, pipeline, limits."""

from __future__ import annotations

import services
import streamlit as st
import ui

from brainsight.models import ARCHITECTURES
from brainsight.reporting import LIMITATIONS

ui.page_header(
    "01 · Overview",
    "BrainSight AI",
    "Segmentation of FLAIR abnormality on single 2-D brain MRI slices of lower-grade glioma "
    "patients, with five architectures trained from scratch, pixel-based quantification and "
    "grounded reporting.",
    ui.chip("research prototype", "warn") + ui.chip("test set locked", "locked"),
)

audit = services.evidence("m1_dataset_audit.json")
if audit:
    sub = audit["subsets"]
    ui.kpis(
        [
            (f"{audit['patients']}", "patients (TCGA LGG)"),
            (f"{audit['slices']:,}", "unique slices after deduplication"),
            (f"{audit['positive_percent']:.2f} %", "slices with annotated abnormality"),
            (f"{audit['fg_percent_all_slices']:.2f} %", "abnormal pixels over all slices"),
            (
                f"{sub['train']['patients']} / {sub['validation']['patients']} / "
                f"{sub['test']['patients']}",
                "patients train / val / test",
            ),
        ]
    )
else:
    ui.note(
        "warn", "Dataset evidence unavailable", "docs/evidence/m1_dataset_audit.json not found."
    )

left, right = st.columns([1.05, 1], gap="large")
with left:
    ui.section("Research objective")
    st.markdown(
        "Compare a standard U-Net, an Attention U-Net, a U-Net with a Transformer bottleneck, "
        "their hybrid, and a multi-task hybrid with a slice-level classifier, under one frozen "
        "protocol: same patient split, preprocessing, loss and schedule; selection on validation "
        "patients only. The segmentation target is the expert-annotated **FLAIR abnormality**; an "
        "empty mask means no annotated abnormality on that slice, not a healthy patient."
    )
    ui.section("Dataset", "verified in M1 · docs/evidence/m1_dataset_audit.json")
    if audit:
        ui.table(
            ["Subset", "Patients", "Slices", "Annotated slices", "Abnormal pixels"],
            [
                [
                    name,
                    s["patients"],
                    f"{s['slices']:,}",
                    f"{s['positive']:,} ({s['positive_percent']:.2f} %)",
                    f"{s['fg_percent']:.3f} %",
                ]
                for name, s in audit["subsets"].items()
            ],
            numeric={1, 2, 3, 4},
        )
        flair_only = audit["channel_equal_to_flair"]["pre_all_slices_patients"]
        st.caption(
            f"Three channels per slice: pre-contrast, FLAIR, post-contrast (256 × 256, uint8). "
            f"{flair_only} patients are FLAIR-only (missing sequences replaced by FLAIR). The "
            "images carry no physical spacing and no verified orientation, so every measurement "
            "is in pixels. Patient-level split, seed 42; the test subset is reserved for the "
            "single final evaluation."
        )

with right:
    ui.section("Architectures", "parameters measured in M3")
    profile = services.evidence("m3_model_profile.json") or {}
    params = {b["arch"]: b["params"] for b in profile.get("benchmark", [])}

    def mark(flag: bool) -> str:
        return "●" if flag else "—"

    ui.table(
        ["ID", "Architecture", "Gates", "Transformer", "Classifier", "Parameters"],
        [
            [
                arch,
                spec.name,
                mark(spec.attention_gates),
                mark(spec.transformer),
                mark(spec.classification),
                ui.fmt(params.get(arch)),
            ]
            for arch, spec in ARCHITECTURES.items()
        ],
        numeric={5},
    )
    st.caption(
        "A1–A4 form a 2 × 2 design (attention gates × Transformer bottleneck); A5 adds a "
        "slice-level classification head to A4. All networks are randomly initialised and "
        "trained from scratch. No architecture is assumed to be the best."
    )

ui.section("System pipeline")
steps = [
    ("01", "Input", "LGG TIFF slice, 3 sequences, validated format"),
    ("02", "Preprocessing", "configuration recorded in each checkpoint"),
    ("03", "Segmentation", "A1–A5 → probability map → mask (p > threshold)"),
    ("04", "Quantification", "area, extent, centroid, perimeter, components in px"),
    ("05", "Findings", "structured JSON: the single source of every number"),
    ("06", "Report", "deterministic template; optional local LLM rephrasing"),
]
st.html(
    f'<div class="bs-flow" style="--n:{len(steps)}">'
    + "".join(
        f"<div class='bs-step'><i>{n}</i><b>{ui.esc(t)}</b><span>{ui.esc(d)}</span></div>"
        for n, t, d in steps
    )
    + "</div>"
)

ui.section("Limitations of this research prototype")
st.markdown("\n".join(f"- {line}" for line in LIMITATIONS))
st.markdown(
    "- Presence is decided per slice from the mask; it is not a patient-level diagnosis.\n"
    "- No tumour grade, laterality, prognosis or physical size is inferred."
)
