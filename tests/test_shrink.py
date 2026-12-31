"""Regression tests for ROI shrink modes: percent (factor) vs distance (fixed px)."""

import numpy as np

from analysis.detection.base_detector import (
    shrink_contour,
    shrink_contour_distance,
    apply_shrink,
)


def _rect_contour():
    """Wide 100x40 rectangle with edge midpoints; centroid at (50, 20)."""
    pts = [(0, 0), (50, 0), (100, 0), (100, 20), (100, 40), (50, 40), (0, 40), (0, 20)]
    return np.array([[p] for p in pts], dtype=np.int32)


def _bbox(contour):
    pts = np.asarray(contour).reshape(-1, 2)
    return (int(pts[:, 0].min()), int(pts[:, 1].min()),
            int(pts[:, 0].max()), int(pts[:, 1].max()))


def test_distance_mode_insets_all_sides_equally():
    contour = _rect_contour()  # x: 0..100, y: 0..40
    shrunk = shrink_contour_distance(contour, 10)
    x0, y0, x1, y1 = _bbox(shrunk)

    # Every edge moves in by ~10 px regardless of the object's width.
    assert abs(x0 - 10) <= 3   # left
    assert abs(x1 - 90) <= 3   # right
    assert abs(y0 - 10) <= 3   # top
    assert abs(y1 - 30) <= 3   # bottom


def test_distance_mode_preserves_shape():
    contour = _rect_contour()
    shrunk = shrink_contour_distance(contour, 8)
    x0, y0, x1, y1 = _bbox(shrunk)

    # Still a wide rectangle (aspect ratio kept), not a radial blob.
    assert (x1 - x0) > (y1 - y0) * 2


def test_percent_mode_is_uneven_on_wide_shapes():
    contour = _rect_contour()
    shrunk = shrink_contour(contour, 0.2)
    x0, y0, x1, y1 = _bbox(shrunk)

    # 20% of the 50 px half-width = 10 px on the sides, but only 20% of the
    # 20 px half-height = 4 px top/bottom — the asymmetry distance mode fixes.
    assert abs(x0 - 10) <= 1
    assert abs(y0 - 4) <= 1


def test_distance_clamps_when_inset_exceeds_size():
    contour = _rect_contour()
    # 60 px inset exceeds the half-height (20), so the region fully erodes away.
    shrunk = shrink_contour_distance(contour, 60)
    pts = np.asarray(shrunk).reshape(-1, 2)
    assert len(pts) == 1 and tuple(int(v) for v in pts[0]) == (50, 20)


def test_apply_shrink_dispatches_by_mode():
    contour = _rect_contour()

    # distance path: uniform ~10 px inset on every edge.
    dist = apply_shrink(contour, "distance", 0.2, 10)
    dx0, dy0, _, _ = _bbox(dist)
    assert abs(dx0 - 10) <= 3 and abs(dy0 - 10) <= 3

    # percent path: uneven (sides inset more than top/bottom).
    pct = apply_shrink(contour, "percent", 0.2, 10)
    px0, py0, _, _ = _bbox(pct)
    assert abs(px0 - 10) <= 1 and abs(py0 - 4) <= 1

    # distance mode with 0 px falls back to the factor (percent behaviour).
    zero = apply_shrink(contour, "distance", 0.2, 0)
    zx0, zy0, _, _ = _bbox(zero)
    assert abs(zx0 - 10) <= 1 and abs(zy0 - 4) <= 1


def test_preset_shrink_fields_round_trip_through_disk_dict():
    """shrink_mode/distance/unit survive save -> disk dict -> read (PresetData + ThresholdPreset)."""
    from config.preset_manager import PresetData
    from config import ThresholdPreset, _preset_entry

    saved = PresetData(
        name="n", description="d", color_space="hsl",
        lower_threshold=[0, 0, 0], upper_threshold=[255, 255, 255],
        min_area=1, max_area=2,
        shrink_mode="distance", shrink_distance=3.5, shrink_unit="mm",
    )
    disk = saved.to_dict()
    assert disk["shrink_mode"] == "distance"
    assert disk["shrink_distance"] == 3.5
    assert disk["shrink_unit"] == "mm"

    preset = ThresholdPreset.from_dict(disk)
    assert preset.shrink_mode == "distance"
    assert preset.shrink_distance == 3.5
    assert preset.shrink_unit == "mm"

    # The API read path must expose them so the frontend can restore the selector.
    entry = _preset_entry(preset, disk)
    assert entry["shrink_mode"] == "distance"
    assert entry["shrink_distance"] == 3.5
    assert entry["shrink_unit"] == "mm"
