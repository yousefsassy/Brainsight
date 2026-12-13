"""M6 mask geometry on masks with known answers, agreement states and visualizations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from brainsight.quantification import (
    agreement_overlay,
    attention_overlay,
    boxes_and_centroids,
    compare_masks,
    contour,
    heatmap,
    label_components,
    mask_image,
    measure_mask,
    overlay,
    prediction_agreement,
)


def blank():
    return np.zeros((256, 256), bool)


def test_empty_mask():
    m = measure_mask(blank())
    fg = m["foreground"]
    assert fg["area_px"] == 0 and fg["percent_of_image"] == 0
    assert fg["centroid"] is None and fg["bounding_box"] is None and fg["circularity"] is None
    assert m["n_components"] == 0 and m["largest_component"] is None and m["components"] == []


def test_rectangle_geometry():
    mask = blank()
    mask[10:30, 100:140] = True  # rows 10..29 (height 20), cols 100..139 (width 40)
    fg = measure_mask(mask)["foreground"]
    assert fg["area_px"] == 800
    assert fg["percent_of_image"] == pytest.approx(800 / 65536 * 100)
    assert fg["bounding_box"] == {
        "x_min": 100,
        "y_min": 10,
        "x_max": 139,
        "y_max": 29,
        "width": 40,
        "height": 20,
    }
    assert fg["centroid"] == {"x": 119.5, "y": 19.5}
    assert fg["perimeter_px"] == pytest.approx(2 * (39 + 19))  # through boundary pixel centres
    assert fg["equivalent_diameter_px"] == pytest.approx(math.sqrt(4 * 800 / math.pi))
    assert not fg["touches_image_border"]


def test_disk_is_nearly_circular():
    y, x = np.mgrid[:256, :256]
    fg = measure_mask((x - 128) ** 2 + (y - 100) ** 2 <= 40**2)["foreground"]
    assert fg["area_px"] == pytest.approx(math.pi * 40**2, rel=0.01)
    assert fg["perimeter_px"] == pytest.approx(2 * math.pi * 40, rel=0.08)
    assert 0.85 < fg["circularity"] <= 1.05
    assert fg["centroid"] == {"x": 128.0, "y": 100.0}


def test_single_pixel_and_border():
    mask = blank()
    mask[0, 255] = True
    fg = measure_mask(mask)["foreground"]
    assert fg["area_px"] == 1 and fg["perimeter_px"] == 0 and fg["circularity"] is None
    assert fg["bounding_box"]["width"] == fg["bounding_box"]["height"] == 1
    assert fg["touches_image_border"]
    full = measure_mask(~blank())["foreground"]
    assert full["percent_of_image"] == 100 and full["touches_image_border"]
    assert full["perimeter_px"] == pytest.approx(4 * 255)


def test_connected_components():
    mask = blank()
    mask[5:10, 5:10] = True  # 25 px
    mask[50:60, 50:60] = True  # 100 px, largest
    mask[10, 10] = True  # touches the first square only at a corner → same region (8-conn.)
    mask[200, 30] = True  # isolated pixel
    labels, n = label_components(mask)
    assert n == 3 and labels[10, 10] == labels[5, 5] == 1
    m = measure_mask(mask)
    assert m["n_components"] == 3 and m["connectivity"] == 8
    assert [c["area_px"] for c in m["components"]] == [100, 26, 1]
    assert m["largest_component"]["bounding_box"]["x_min"] == 50
    assert m["foreground"]["area_px"] == 127 and m["foreground"]["circularity"] is None
    assert m["foreground"]["perimeter_px"] == pytest.approx(
        sum(c["perimeter_px"] for c in m["components"])
    )


def test_mask_validation():
    with pytest.raises(ValueError):
        measure_mask(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        measure_mask(np.full((4, 4), 2))
    assert measure_mask(np.eye(4, dtype=np.uint8))["n_components"] == 1


def test_compare_masks():
    a, b = blank(), blank()
    a[0:10, 0:10] = True
    b[0:10, 5:15] = True
    r = compare_masks(a, b)
    assert r["dice"] == pytest.approx(0.5) and r["iou"] == pytest.approx(50 / 150)
    assert r["centroid_distance_px"] == pytest.approx(5.0) and r["area_difference_px"] == 0
    empty = compare_masks(blank(), blank())
    assert empty["dice"] == 1 and empty["centroid_distance_px"] is None
    assert compare_masks(a, blank())["dice"] == 0


@pytest.mark.parametrize(
    ("present", "prob", "state"),
    [
        (True, 0.9, "positive_agreement"),
        (False, 0.1, "negative_agreement"),
        (True, 0.2, "disagreement"),
        (False, 0.7, "disagreement"),
        (True, None, "classification_unavailable"),
    ],
)
def test_prediction_agreement(present, prob, state):
    r = prediction_agreement(present, prob)
    assert r["state"] == state and r["segmentation_positive"] == present


def test_visualizations():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mask = blank()
    mask[100:120, 100:130] = True
    m = measure_mask(mask)
    for out in (
        mask_image(mask),
        overlay(image, mask),
        contour(image, mask),
        boxes_and_centroids(image, m),
        heatmap(rng.random((256, 256))),
        attention_overlay(image, rng.random((32, 32)).astype(np.float32)),
    ):
        assert out.shape == (256, 256, 3) and out.dtype == np.uint8
    assert (overlay(image, blank()) == image[..., 1:2]).all()  # no mask → plain FLAIR
    assert (contour(image, mask)[110, 115] == image[110, 115, 1]).all()  # interior untouched


def test_agreement_overlay_colours_each_class():
    image = np.zeros((256, 256, 3), np.uint8)
    pred, truth = blank(), blank()
    pred[10:20, 10:30] = True  # columns 10-19 TP, 20-29 FP
    truth[10:20, 0:20] = True  # columns 0-9 FN
    out = agreement_overlay(image, pred, truth, colors=((0, 100, 0), (100, 0, 0), (0, 0, 100)))
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8
    assert tuple(out[15, 15]) == (0, 60, 0)  # TP: alpha 0.6 over a black image
    assert tuple(out[15, 25]) == (60, 0, 0)  # FP
    assert tuple(out[15, 5]) == (0, 0, 60)  # FN
    assert (out[100, 100] == 0).all()  # background untouched
