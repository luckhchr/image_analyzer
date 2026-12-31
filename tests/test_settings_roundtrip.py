"""
Safety-net tests: every detection/evaluation setting survives the preset and
report round-trips (backend side).

Guarantees that the backend never silently drops a setting the frontend sends:
  - SavePresetRequest / UpdatePresetRequest retain every top-level field
  - PresetData persists them to disk (to_dict) and the read path
    (ThresholdPreset.from_dict + _preset_entry) forwards them back
  - ReportGenerationRequest carries the full settings snapshot
  - verify_evaluations re-applies the client's min-segment threshold and uses
    the clipped pixel count for BOTH polygon and rect segment areas (parity)

If a new top-level preset field is added to the frontend, add it here too.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from config import EXTRA_PRESET_KEYS, ThresholdPreset, _preset_entry
from config.preset_manager import PresetData, PresetManager
from api.analysis_routes import SavePresetRequest, UpdatePresetRequest
from reports.models import ReportGenerationRequest
from reports.measurement_verify import (
    MeasurementError,
    _passes_min_segment,
    verify_evaluations,
)

UPLOADS_DIR = Path(__file__).parent.parent / "data" / "uploads"


# ── Full-field fixture: one of every setting the frontend can send ───────

FULL_EVAL_DEFAULTS = {
    "segmentation_type": "circle",
    "segment_size": 40,
    "min_segment_area": 1234.0,
    "min_segment_mode": "percent",
    "min_segment_percent": 50.0,
    "evaluation_max_mp": 12.0,
    "overlay_show_segment_outlines": True,
    "overlay_show_com_overlay": False,
    "overlay_com_metric": "L*",
    "circle_rows": 3,
    "diametral_axis": "x",
}

FULL_PIXEL_CONFIG = {
    "mode": "hsl",
    "histogramVariable": "L*",
    "histogramScope": "object",
    "histogramBins": 24,
}

FULL_SAM = {"model": "sam_vit_h", "points": []}
FULL_CANNY = {"low": 50, "high": 150}
FULL_POST = {"method": "morphology", "iterations": 2}
FULL_EXCLUDE = {"top": True, "bottom": False, "left": False, "right": False}


def _full_save_request() -> SavePresetRequest:
    return SavePresetRequest(
        preset_id="p1",
        name="Full",
        description="every setting",
        category="zzz_safety_net",
        color_space="hsl",
        lower_threshold=[1, 2, 3],
        upper_threshold=[4, 5, 6],
        min_area=111.0,
        max_area=222.0,
        shrink_factor=0.25,
        inverse_shrink=True,
        exclude_sides=True,
        object_height_mm=10.0,
        camera_height_mm=20.0,
        camera_offset_x_mm=1.5,
        camera_offset_y_mm=-2.5,
        detection_method="canny",
        canny_settings=FULL_CANNY,
        sam_settings=FULL_SAM,
        post_processing=FULL_POST,
        evaluation_defaults=FULL_EVAL_DEFAULTS,
        pixel_config=FULL_PIXEL_CONFIG,
    )


# ── Request models retain every field ────────────────────────────────────


def test_save_request_retains_all_fields():
    r = _full_save_request()
    assert r.exclude_sides is True
    assert r.object_height_mm == 10.0
    assert r.camera_height_mm == 20.0
    assert r.camera_offset_x_mm == 1.5
    assert r.camera_offset_y_mm == -2.5
    assert r.canny_settings == FULL_CANNY
    assert r.sam_settings == FULL_SAM
    assert r.post_processing == FULL_POST
    assert r.evaluation_defaults == FULL_EVAL_DEFAULTS
    assert r.pixel_config == FULL_PIXEL_CONFIG


def test_update_request_retains_all_fields():
    r = UpdatePresetRequest(
        exclude_sides=True,
        object_height_mm=10.0,
        camera_height_mm=20.0,
        camera_offset_x_mm=1.5,
        camera_offset_y_mm=-2.5,
        canny_settings=FULL_CANNY,
        sam_settings=FULL_SAM,
        post_processing=FULL_POST,
        evaluation_defaults=FULL_EVAL_DEFAULTS,
        pixel_config=FULL_PIXEL_CONFIG,
    )
    assert r.exclude_sides is True
    assert r.sam_settings == FULL_SAM
    assert r.pixel_config == FULL_PIXEL_CONFIG
    assert r.evaluation_defaults == FULL_EVAL_DEFAULTS


# ── PresetData persists every field to disk, read path forwards them ─────


def _request_to_preset_data(r: SavePresetRequest) -> PresetData:
    """Mirror of the save_preset handler construction (analysis_routes.py)."""
    return PresetData(
        name=r.name,
        description=r.description,
        color_space=r.color_space,
        lower_threshold=r.lower_threshold,
        upper_threshold=r.upper_threshold,
        min_area=r.min_area,
        max_area=r.max_area,
        shrink_factor=r.shrink_factor,
        inverse_shrink=r.inverse_shrink,
        exclude_sides=r.exclude_sides,
        object_height_mm=r.object_height_mm,
        camera_height_mm=r.camera_height_mm,
        camera_offset_x_mm=r.camera_offset_x_mm,
        camera_offset_y_mm=r.camera_offset_y_mm,
        detection_method=r.detection_method or "threshold",
        canny_settings=r.canny_settings,
        sam_settings=r.sam_settings,
        post_processing=r.post_processing,
        evaluation_defaults=r.evaluation_defaults,
        pixel_config=r.pixel_config,
    )


def test_preset_data_to_dict_persists_every_field():
    data = _request_to_preset_data(_full_save_request()).to_dict()
    # Every top-level field the frontend sends must reach the JSON on disk.
    for key in (
        "exclude_sides", "object_height_mm", "camera_height_mm",
        "camera_offset_x_mm", "camera_offset_y_mm",
        "detection_method", "canny_settings", "sam_settings",
        "post_processing", "evaluation_defaults", "pixel_config",
    ):
        assert key in data, f"PresetData.to_dict dropped '{key}'"
    assert data["sam_settings"] == FULL_SAM
    assert data["pixel_config"] == FULL_PIXEL_CONFIG
    assert data["evaluation_defaults"]["min_segment_mode"] == "percent"


def test_disk_round_trip_preserves_extra_keys(tmp_path):
    """save -> disk -> read: extra top-level keys survive verbatim."""
    manager = PresetManager()
    original_dir = manager.presets_dir
    manager.presets_dir = tmp_path  # isolate from the real config dir
    try:
        request = _full_save_request()
        assert manager.save_preset(request.category, request.preset_id, _request_to_preset_data(request))

        on_disk = json.loads((tmp_path / f"{request.category}.json").read_text())["presets"][request.preset_id]
        # Persisted on disk:
        for key in EXTRA_PRESET_KEYS + ("evaluation_defaults",):
            assert key in on_disk, f"disk JSON dropped '{key}'"
    finally:
        manager.presets_dir = original_dir

    # Read path (ConfigManager.get_category_presets delegates to this):
    entry = _preset_entry(ThresholdPreset.from_dict(on_disk), on_disk)
    for key in EXTRA_PRESET_KEYS:
        assert key in entry, f"read path dropped '{key}'"
    assert entry["sam_settings"] == FULL_SAM
    assert entry["pixel_config"] == FULL_PIXEL_CONFIG
    assert entry["evaluation_defaults"] == FULL_EVAL_DEFAULTS
    # Modelled fields still present:
    assert entry["exclude_sides"] is True
    assert entry["detection_method"] == "canny"


def test_extra_preset_keys_covers_preset_data_fields():
    """Any top-level PresetData field not modelled on ThresholdPreset must be
    listed in EXTRA_PRESET_KEYS, otherwise the read path silently drops it."""
    for field in PresetData.__dataclass_fields__:
        if field in ("name", "description", "color_space", "lower_threshold",
                     "upper_threshold", "min_area", "max_area", "shrink_factor",
                     "inverse_shrink", "shrink_mode", "shrink_distance", "shrink_unit",
                     "detection_method", "canny_settings",
                     "post_processing", "evaluation_defaults"):
            continue
        assert field in EXTRA_PRESET_KEYS, (
            f"PresetData field '{field}' is neither modelled on ThresholdPreset "
            f"nor in EXTRA_PRESET_KEYS — the read path would drop it"
        )


# ── Report request carries the full settings snapshot ────────────────────


def test_report_request_retains_settings_snapshot():
    snapshot = {
        "detection": {"method": "canny", "canny": FULL_CANNY, "sam": FULL_SAM,
                      "post_processing": FULL_POST, "exclude_sides": FULL_EXCLUDE},
        "evaluation": FULL_EVAL_DEFAULTS,
        "overlay": {"mode": "classification", "opacity": 0.9},
        "pixel": FULL_PIXEL_CONFIG,
    }
    req = ReportGenerationRequest(
        templateId="t", sessionId="s", evaluations=[], detections=[], settings=snapshot,
    )
    assert req.settings == snapshot
    assert req.settings["evaluation"]["min_segment_mode"] == "percent"
    assert req.settings["pixel"]["histogramBins"] == 24


# ── Min-segment filter (parity with the client) ──────────────────────────


def _m(**overrides) -> dict:
    base = {"min_segment_mode": "absolute", "min_segment_area": 0.0, "min_segment_percent": 0.0}
    base.update(overrides)
    return base


def test_passes_min_segment_off_keeps_everything():
    assert _passes_min_segment(0, 1000, _m(), 1.0) is True
    assert _passes_min_segment(0, None, _m(), 1.0) is True


def test_passes_min_segment_absolute():
    # 100 px² at scale 1.0, threshold 250 px² -> dropped
    assert _passes_min_segment(100, None, _m(min_segment_area=250.0), 1.0) is False
    assert _passes_min_segment(300, None, _m(min_segment_area=250.0), 1.0) is True
    # Down-sampled by 0.5: area is in scaled space, threshold in original px².
    # 100 scaled px² == 400 original px² -> passes a 250 px² threshold.
    assert _passes_min_segment(100, None, _m(min_segment_area=250.0), 0.5) is True
    # 25 scaled px² == 100 original px² -> fails a 250 px² threshold.
    assert _passes_min_segment(25, None, _m(min_segment_area=250.0), 0.5) is False


def test_passes_min_segment_percent():
    # 50% of nominal 1000 -> need >= 500
    assert _passes_min_segment(400, 1000, _m(min_segment_mode="percent", min_segment_percent=50), 1.0) is False
    assert _passes_min_segment(500, 1000, _m(min_segment_mode="percent", min_segment_percent=50), 1.0) is True
    # Nominal unknown -> keep (cannot evaluate)
    assert _passes_min_segment(1, None, _m(min_segment_mode="percent", min_segment_percent=50), 1.0) is True
    # 0% -> keep
    assert _passes_min_segment(0, 1000, _m(min_segment_mode="percent", min_segment_percent=0), 1.0) is True
    # Scaled: 200 scaled px² at 0.5 == 800 original px² vs 50% of 1000 -> passes
    assert _passes_min_segment(200, 1000, _m(min_segment_mode="percent", min_segment_percent=50), 0.5) is True


# ── End-to-end verify_evaluations min-size filter + polygon area parity ──


@pytest.fixture()
def solid_image():
    """400x300 image: left half green, right half red-ish (uniform regions)."""
    path = UPLOADS_DIR / "zzz_roundtrip_test.png"
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, :200] = (32, 148, 27)
    arr[:, 200:] = (200, 60, 90)
    Image.fromarray(arr).save(path)
    yield path, arr
    path.unlink(missing_ok=True)


def _measurement(path, w, h, **overrides):
    m = {
        "image_path": str(path), "width": w, "height": h, "max_mp": None,
        "lut_id": None, "class_config": None,
        "outer_contour": None, "inner_contour": None,
    }
    m.update(overrides)
    return m


def test_verify_polygon_area_is_clipped_count(solid_image):
    """Polygon segment area = valid pixel count (NOT the nominal shoelace area).

    A 100x100 polygon (nominal 10000) half-removed by an inner contour keeps
    ~5000 px. The reported area must be the measured count, not the 10000
    nominal the client would have sent if it still used polygonArea().
    """
    path, _ = solid_image
    evs = [{
        "object_id": "obj_p",
        "segments": [{
            "area": 10000, "avg_lab": {"l": 1, "a": 1, "b": 1},  # forged nominal
            "nominal_area": 10000,
            "geometry": {"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        }],
        "measurement": _measurement(path, 400, 300,
                                    inner_contour=[[0, 0], [50, 0], [50, 100], [0, 100]]),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    # Roughly the right half (5000 px), clearly not the 10000 nominal.
    assert 3500 < seg["area"] < 6500
    assert seg["area"] < 9000  # proves it is the clipped count, not the nominal


def test_verify_min_segment_percent_filters_edge_segments(solid_image):
    """Two square_grid-style rects; the outer ROI clips the second to a 50x100
    sliver. At a 75% threshold the sliver (50% of nominal) is dropped, the full
    one kept. (square_grid is the segment type whose edge cells get clipped.)"""
    path, _ = solid_image
    evs = [{
        "object_id": "obj_pct",
        "segments": [
            # Fully inside the ROI: 100x100 = 10000 px (100% of nominal)
            {"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
             "nominal_area": 10000,
             "geometry": {"rect": [0, 0, 100, 100]}},
            # Half-clipped by the ROI: defined 100x100 but only ~50x100 valid
            {"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
             "nominal_area": 10000,
             "geometry": {"rect": [100, 0, 100, 100]}},
        ],
        "measurement": _measurement(
            path, 400, 300,
            outer_contour=[[0, 0], [150, 0], [150, 100], [0, 100]],  # valid region
            min_segment_mode="percent", min_segment_area=0, min_segment_percent=75,
        ),
    }]
    verify_evaluations(evs)
    segs = evs[0]["segments"]
    # Only the fully-inside segment survives the 75% threshold.
    assert len(segs) == 1
    assert segs[0]["geometry"]["rect"][0] == 0  # the first (unclipped) rect


def test_verify_min_segment_absolute_filters_small_segments(solid_image):
    path, _ = solid_image
    evs = [{
        "object_id": "obj_abs",
        "segments": [
            {"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
             "geometry": {"rect": [200, 0, 100, 100]}},   # 10000 px, kept
            {"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
             "geometry": {"rect": [200, 110, 20, 10]}},    # 200 px, dropped
        ],
        "measurement": _measurement(
            path, 400, 300,
            min_segment_mode="absolute", min_segment_area=1000, min_segment_percent=0,
        ),
    }]
    verify_evaluations(evs)
    assert [s["area"] for s in evs[0]["segments"]] == [100 * 100]


def test_verify_min_segment_drops_empty_evaluation(solid_image):
    """When every segment falls below the threshold the whole evaluation is
    removed (client already filters it; server stays in parity)."""
    path, _ = solid_image
    evs = [
        {"object_id": "obj_dropped",
         "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                       "geometry": {"rect": [200, 0, 10, 10]}}],  # 100 px
         "measurement": _measurement(path, 400, 300,
                                     min_segment_mode="absolute", min_segment_area=1000)},
        {"object_id": "obj_kept",
         "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                       "geometry": {"rect": [200, 110, 100, 100]}}],  # 10000 px
         "measurement": _measurement(path, 400, 300,
                                     min_segment_mode="absolute", min_segment_area=1000)},
    ]
    verify_evaluations(evs)
    assert [ev["object_id"] for ev in evs] == ["obj_kept"]


def test_verify_invalid_min_segment_mode_rejected(solid_image):
    path, _ = solid_image
    evs = [{
        "object_id": "obj_bad",
        "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                      "geometry": {"rect": [200, 0, 10, 10]}}],
        "measurement": _measurement(path, 400, 300, min_segment_mode="bogus"),
    }]
    with pytest.raises(MeasurementError):
        verify_evaluations(evs)


def test_verify_min_segment_percent_out_of_range_rejected(solid_image):
    path, _ = solid_image
    evs = [{
        "object_id": "obj_range",
        "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                      "geometry": {"rect": [200, 0, 10, 10]}}],
        "measurement": _measurement(path, 400, 300,
                                    min_segment_mode="percent", min_segment_percent=150),
    }]
    with pytest.raises(MeasurementError):
        verify_evaluations(evs)
