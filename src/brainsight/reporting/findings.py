"""Structured findings: the single source of every statement and number in a report.

Schema (``SCHEMA_VERSION``), all JSON-serializable::

    schema_version, generated_at
    model        identity and provenance of the checkpoint (no file paths)
    image        size, channel order, optional local source name (never sent to an LLM)
    prediction   abnormality_present (from the mask), threshold, raw probabilities
    measurements quantification.measure_mask() output (px, px², % of image)
    location     whole-mask centroid / bounding box, absolute and as a fraction of the image
    agreement    quantification.prediction_agreement() output
    warnings     conditions specific to this prediction
    limitations  fixed statements that apply to every report
"""

from __future__ import annotations

import json
from datetime import datetime

from brainsight.inference.predictor import CHANNELS, Prediction
from brainsight.quantification import measure_mask, prediction_agreement

SCHEMA_VERSION = "1.0"
SMALL_REGION_PX = 20  # shortcut: fixed reporting cue for tiny regions, not a tuned threshold

LIMITATIONS = (
    "Research prototype output; not a diagnosis and not clinically validated.",
    "The segmentation target is FLAIR abnormality on a single 2-D slice.",
    "Measurements are in pixels: the images carry no verified physical spacing, so no sizes in "
    "mm or cm and no volumes are given.",
    "Positions are image-array coordinates; anatomical orientation (including sides) is not "
    "verified and is not reported.",
    "Probabilities are raw model outputs and are not calibrated confidence.",
    "Attention maps visualize model weighting and are not proof of correct reasoning.",
)


def build_findings(
    prediction: Prediction, measurements: dict | None = None, source_name: str | None = None
) -> dict:
    measurements = measurements or measure_mask(prediction.mask)
    fg = measurements["foreground"]
    present = fg["area_px"] > 0
    prob = prediction.probability
    agreement = prediction_agreement(present, prediction.cls_probability)
    h, w = measurements["image_height"], measurements["image_width"]
    prov = prediction.provenance

    warnings = list(prediction.warnings)
    if agreement["state"] == "disagreement":
        warnings.append(
            "the slice classifier and the segmentation disagree on abnormality presence; "
            "the segmentation is shown unchanged"
        )
    if any(c["touches_image_border"] for c in measurements["components"]):
        warnings.append("a predicted region touches the image border")
    small = [c for c in measurements["components"] if c["area_px"] < SMALL_REGION_PX]
    if small:
        warnings.append(
            f"{len(small)} predicted region(s) smaller than {SMALL_REGION_PX} px²; shape "
            "measures of very small regions are unreliable"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": dict(prov),
        "image": {
            "source_name": source_name,
            "height": h,
            "width": w,
            "channels": list(CHANNELS),
        },
        "prediction": {
            "abnormality_present": present,
            "presence_source": "segmentation mask (any pixel above threshold)",
            "threshold": prediction.threshold,
            "max_probability": float(prob.max()),
            "mean_probability_in_mask": float(prob[prediction.mask].mean()) if present else None,
            "classification_probability": prediction.cls_probability,
            "probability_type": "raw model output (uncalibrated)",
        },
        "measurements": measurements,
        "location": {
            "coordinate_system": measurements["units"]["coordinates"],
            "centroid": fg["centroid"],
            "centroid_fraction": {
                "x": fg["centroid"]["x"] / (w - 1),
                "y": fg["centroid"]["y"] / (h - 1),
            }
            if present
            else None,
            "bounding_box": fg["bounding_box"],
        },
        "agreement": agreement,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
    }


def findings_json(findings: dict) -> str:
    return json.dumps(findings, indent=2, allow_nan=False)
