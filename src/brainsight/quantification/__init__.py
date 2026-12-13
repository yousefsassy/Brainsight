"""Mask geometry in pixels, prediction agreement and visualizations (M6). Typical use::

from brainsight.quantification import measure_mask, prediction_agreement, summary_figure
m = measure_mask(pred.mask)            # area px², % of image, bbox, centroid, perimeter, components
prediction_agreement(pred.mask.any(), pred.cls_probability)
"""

from brainsight.quantification.measures import (
    CONNECTIVITY,
    UNITS,
    as_mask,
    boundary,
    compare_masks,
    label_components,
    measure_mask,
    perimeter,
    prediction_agreement,
    region_measures,
)
from brainsight.quantification.visualize import (
    agreement_overlay,
    attention_overlay,
    boxes_and_centroids,
    contour,
    flair,
    heatmap,
    mask_image,
    overlay,
    summary_figure,
)

__all__ = [
    "agreement_overlay",
    "CONNECTIVITY",
    "UNITS",
    "as_mask",
    "attention_overlay",
    "boundary",
    "boxes_and_centroids",
    "compare_masks",
    "contour",
    "flair",
    "heatmap",
    "label_components",
    "mask_image",
    "measure_mask",
    "overlay",
    "perimeter",
    "prediction_agreement",
    "region_measures",
    "summary_figure",
]
