"""Markdown report from structured findings: deterministic narrative, or a validated LLM one."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from brainsight.reporting.findings import findings_json
from brainsight.reporting.llm import (
    SYSTEM_PROMPT,
    LLMProvider,
    OpenAICompatibleProvider,
    llm_payload,
    validate_narrative,
)

MAX_COMPONENT_ROWS = 10


@dataclass
class Report:
    text: str  # Markdown
    mode: str  # "template" | "llm"
    narrative: dict
    llm: str | None = None  # provider description when mode == "llm"
    fallback_reason: str | None = None  # why an attempted LLM narrative was not used
    validation_errors: list[str] = field(default_factory=list)


def _f(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def template_narrative(findings: dict) -> dict:
    """Deterministic narrative; uses only values in ``findings`` and passes the LLM validator."""
    pred, m, agr = findings["prediction"], findings["measurements"], findings["agreement"]
    present = pred["abnormality_present"]
    if present:
        fg, big = m["foreground"], m["largest_component"]
        b, c = big["bounding_box"], big["centroid"]
        circ = (
            f"circularity {big['circularity']:.2f}"
            if big["circularity"] is not None
            else "circularity not computed for a region this small"
        )
        text = (
            f"The model segmented FLAIR abnormality in {m['n_components']} connected region(s) "
            f"totalling {fg['area_px']} px² ({fg['percent_of_image']:.2f}% of the image). "
            f"The largest region covers {big['area_px']} px², with a bounding box of "
            f"{b['width']} × {b['height']} px and its centroid at x = {c['x']:.1f}, "
            f"y = {c['y']:.1f} (image coordinates). Its contour perimeter is "
            f"{big['perimeter_px']:.1f} px, equivalent circular diameter "
            f"{big['equivalent_diameter_px']:.1f} px, and {circ}."
        )
        impression = "FLAIR abnormality predicted on this slice by the segmentation model."
    else:
        text = (
            f"No pixel exceeded the segmentation threshold of {pred['threshold']:g}, so no FLAIR "
            f"abnormality region was segmented on this slice. The highest pixel probability "
            f"(raw model output) was {pred['max_probability']:.2f}."
        )
        impression = "No FLAIR abnormality predicted on this slice by the segmentation model."
    text += {
        "positive_agreement": " The slice classifier (raw probability {p:.2f}) agrees.",
        "negative_agreement": " The slice classifier (raw probability {p:.2f}) agrees.",
        "disagreement": " The slice classifier (raw probability {p:.2f}) disagrees with the "
        "segmentation; the segmentation is reported unchanged.",
        "classification_unavailable": " This model has no slice classifier; presence is derived "
        "from the segmentation mask.",
    }[agr["state"]].format(p=agr["classification_probability"])  # p is None without a classifier
    return {"abnormality_detected": present, "findings_text": text, "impression": impression}


def render_report(findings: dict, narrative: dict, source: str) -> str:
    model, img, pred = findings["model"], findings["image"], findings["prediction"]
    m, agr = findings["measurements"], findings["agreement"]
    fg = m["foreground"]
    status = (
        "**DEVELOPMENT checkpoint: not a trained result**"
        if model["development_checkpoint"]
        else "M5 main run, validation-selected epoch"
    )
    bbox = fg["bounding_box"]
    lines = [
        "# BrainSight AI: FLAIR abnormality segmentation report",
        "",
        "> Research prototype output. Not a diagnosis and not clinically validated.",
        "",
        f"- **Narrative source:** {source}",
        f"- **Generated:** {findings['generated_at']} "
        f"(findings schema {findings['schema_version']})",
        "",
        "## Model",
        "",
        "| | |",
        "|---|---|",
        f"| Architecture | {model['arch']}: {model['arch_name']} |",
        f"| Experiment / seed | {model['experiment']} / {model['seed']} |",
        f"| Checkpoint | {model['checkpoint_kind']}, epoch {model['epoch']}, "
        f"sha256 {model['checkpoint_sha256'][:12]}, commit {str(model['git_commit'])[:7]} |",
        f"| Validation patient Dice at that epoch | {_f(model['validation_patient_dice'], 4)} |",
        f"| Status | {status} |",
        "",
        "## Image",
        "",
        f"{img['width']} × {img['height']} px, channels {', '.join(img['channels'])}"
        + (f"; source `{img['source_name']}`" if img["source_name"] else "")
        + ".",
        "",
        "## Findings",
        "",
        narrative["findings_text"],
        "",
        "## Measurements (pixel units)",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Abnormality present (from mask, p > {pred['threshold']:g}) | "
        f"{'yes' if pred['abnormality_present'] else 'no'} |",
        f"| Foreground area | {fg['area_px']} px² ({fg['percent_of_image']:.2f}% of image) |",
        f"| Connected regions ({m['connectivity']}-connectivity) | {m['n_components']} |",
        "| Bounding box x, y (min–max) | "
        + (
            f"{bbox['x_min']}–{bbox['x_max']}, {bbox['y_min']}–{bbox['y_max']} "
            f"({bbox['width']} × {bbox['height']} px) |"
            if bbox
            else "n/a |"
        ),
        "| Centroid x, y | "
        + (
            f"{fg['centroid']['x']:.1f}, {fg['centroid']['y']:.1f} |" if fg["centroid"] else "n/a |"
        ),
        f"| Total contour perimeter | {fg['perimeter_px']:.1f} px |",
        f"| Equivalent circular diameter | {fg['equivalent_diameter_px']:.1f} px |",
        "",
        f"Coordinates: {m['units']['coordinates']}.",
        "",
    ]
    if m["components"]:
        lines += [
            "## Regions",
            "",
            "| # | Area px² | Centroid x, y | Box w × h px | Perimeter px | Eq. diam. px | "
            "Circularity | Touches border |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for i, c in enumerate(m["components"][:MAX_COMPONENT_ROWS], 1):
            b = c["bounding_box"]
            lines.append(
                f"| {i} | {c['area_px']} | {c['centroid']['x']:.1f}, {c['centroid']['y']:.1f} | "
                f"{b['width']} × {b['height']} | {c['perimeter_px']:.1f} | "
                f"{c['equivalent_diameter_px']:.1f} | {_f(c['circularity'], 2)} | "
                f"{'yes' if c['touches_image_border'] else 'no'} |"
            )
        if len(m["components"]) > MAX_COMPONENT_ROWS:
            lines.append(f"\n{len(m['components']) - MAX_COMPONENT_ROWS} smaller regions omitted.")
        lines.append("")
    lines += [
        "## Prediction reliability",
        "",
        f"- Classifier/segmentation agreement: **{agr['state'].replace('_', ' ')}**",
        f"- Slice classifier probability: {_f(pred['classification_probability'], 3)}",
        f"- Maximum pixel probability: {pred['max_probability']:.3f}; mean inside mask: "
        f"{_f(pred['mean_probability_in_mask'], 3)}",
        f"- All probabilities are {pred['probability_type']}, not clinical confidence.",
        "",
        "## Impression",
        "",
        narrative["impression"],
        "",
        "## Warnings",
        "",
        *([f"- {w}" for w in findings["warnings"]] or ["- None for this prediction."]),
        "",
        "## Limitations",
        "",
        *[f"- {x}" for x in findings["limitations"]],
        "",
    ]
    return "\n".join(lines)


def generate_report(
    findings: dict, provider: LLMProvider | None = None, use_llm: bool = True
) -> Report:
    """LLM narrative when a provider is given or configured and its output validates; otherwise
    the deterministic template. The template path never needs a network."""
    template = template_narrative(findings)
    source = "Template (deterministic, offline)"
    if not use_llm:
        return Report(render_report(findings, template, source), "template", template)
    provider = provider or OpenAICompatibleProvider.from_env()
    if provider is None:
        return Report(
            render_report(findings, template, source),
            "template",
            template,
            fallback_reason="no LLM configured",
        )
    try:
        raw = provider.complete(SYSTEM_PROMPT, json.dumps(llm_payload(findings)))
    except Exception as exc:  # any provider failure (network, HTTP, malformed body) → template
        return Report(
            render_report(findings, template, source),
            "template",
            template,
            fallback_reason=f"LLM unavailable: {type(exc).__name__}: {exc}",
        )
    narrative, errors = validate_narrative(raw, findings)
    if narrative is None:
        return Report(
            render_report(findings, template, source),
            "template",
            template,
            fallback_reason="LLM output failed validation",
            validation_errors=errors,
        )
    source = (
        f"LLM-generated ({provider.describe()}); narrative validated against the structured "
        "findings, tables and limitations template-generated"
    )
    return Report(render_report(findings, narrative, source), "llm", narrative, provider.describe())


def save_report(report: Report, findings: dict, out_dir: str | Path) -> dict:
    """Write ``report.md`` and ``findings.json``; keep outputs out of Git (patient-derived)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"report": out / "report.md", "findings": out / "findings.json"}
    paths["report"].write_text(report.text, encoding="utf-8")
    paths["findings"].write_text(findings_json(findings), encoding="utf-8")
    return paths
