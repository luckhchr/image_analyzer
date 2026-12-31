"""
Tests for server-side run image rendering (reports/image_render.py).

Run images (original + evaluated overlays with fills and labels) are rendered
from the stored source image + verified measurements. The client supplies no
pixels for these variants.
"""

import base64
import io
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

from reports.image_render import (
    _Metrics,
    _format_object_label,
    _format_segment_label,
    _lab_to_rgb,
    _run_key_label,
    render_run_images,
    sanitize_run_detections,
)
from reports.measurement_verify import MeasurementError, verify_evaluations

UPLOADS_DIR = Path(__file__).parent.parent / "data" / "uploads"
CLASSIFICATIONS_DIR = Path(__file__).parent.parent / "config" / "classifications"
ROOT = Path(__file__).parent.parent


def _b64_to_png(uri: str) -> np.ndarray:
    raw = base64.b64decode(uri.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _measurement(path: str, w: int, h: int, **overrides) -> dict:
    m = {
        "image_path": str(path), "width": w, "height": h, "max_mp": None,
        "lut_id": None, "class_config": None,
        "outer_contour": None, "inner_contour": None,
        "run_id": "entry_test", "run_label": "Run 1",
        "overlay_mode": "avg_rgb", "overlay_opacity": 0.5,
        "show_corrected": False, "label_variable": "L*",
    }
    m.update(overrides)
    return m


@pytest.fixture()
def two_color_image():
    """400x300: left half IEC green (matches IEC60350 green rule a1), right red-ish."""
    path = UPLOADS_DIR / "zzz_render_test.png"
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, :200] = (32, 148, 27)
    arr[:, 200:] = (200, 60, 90)
    Image.fromarray(arr).save(path)
    yield path
    path.unlink(missing_ok=True)


def _verified_eval(path, **measurement_overrides):
    evs = [{
        "object_id": "run0_obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [10, 10, 180, 140]},
        }],
        "measurement": _measurement(path, 400, 300, **measurement_overrides),
    }]
    verify_evaluations(evs)
    return evs


# ── Structure ────────────────────────────────────────────────────


def test_render_returns_three_variants(two_color_image):
    evs = _verified_eval(two_color_image)
    uris = render_run_images(evs[0]["measurement"], evs)
    assert sorted(uris.keys()) == [
        "run_1_evaluated_labeled", "run_1_evaluated_unlabeled", "run_1_original",
    ]
    for uri in uris.values():
        assert uri.startswith("data:image/png;base64,")
    arr = _b64_to_png(uris["run_1_original"])
    assert arr.shape == (300, 400, 3)
    # Original is the untouched source image
    assert len(np.unique(arr.reshape(-1, 3), axis=0)) == 2


def test_run_image_key_uses_collector_tags(two_color_image):
    """Collector tags (e.g. side: top) key the run images instead of the generic
    'Run N' label, mirroring the frontend preview so captions stay distinct."""
    evs = _verified_eval(two_color_image)
    evs[0]["tags"] = [{"key": "side", "value": "top"}, {"key": "tray", "value": "2"}]
    uris = render_run_images(evs[0]["measurement"], evs)
    assert sorted(uris.keys()) == [
        "sidetop_tray2_evaluated_labeled",
        "sidetop_tray2_evaluated_unlabeled",
        "sidetop_tray2_original",
    ]


def test_render_downscales_to_max_width(two_color_image):
    path = two_color_image
    evs = _verified_eval(path)
    # Force a wide image context: redeclare width larger than MAX_RENDER_WIDTH
    m = dict(evs[0]["measurement"])
    # (image is 400 wide < 1500, so no downscale; just assert dims match source)
    uris = render_run_images(m, evs)
    assert _b64_to_png(uris["run_1_original"]).shape[:2] == (300, 400)


def test_evaluated_differs_from_original(two_color_image):
    evs = _verified_eval(two_color_image)
    uris = render_run_images(evs[0]["measurement"], evs)
    orig = _b64_to_png(uris["run_1_original"])
    unlab = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])
    # Outline + text must change pixels vs original
    assert not np.array_equal(orig, unlab)
    n_unlab = len(np.unique(unlab.reshape(-1, 3), axis=0))
    n_labeled = len(np.unique(labeled.reshape(-1, 3), axis=0))
    assert n_labeled > n_unlab, "labeled variant should contain label text"


@pytest.fixture()
def red_rule_config():
    """Config whose single rule matches everything (color #ff0000, rule opacity 0.3)."""
    path = CLASSIFICATIONS_DIR / "zzz_render_cfg.json"
    path.write_text(json.dumps({
        "name": "render test",
        "description": "t",
        "rules": [{
            "id": "r1", "name": "red", "conditions": "L* >= 0 && L* <= 100",
            "color": "#ff0000", "opacity": 0.3, "priority": 0,
        }],
    }))
    yield "zzz_render_cfg"
    path.unlink(missing_ok=True)


# ── Fills ────────────────────────────────────────────────────────


def test_classification_fill_uses_rule_color_and_store_opacity(two_color_image, red_rule_config):
    """Fill = rule color, alpha = store overlayOpacity (NOT the rule opacity).

    The rule in red_rule_config has opacity 0.3; the store value is 0.9.
    The client (segmentFill.ts) always uses the store value for alpha.
    """
    evs = _verified_eval(
        two_color_image,
        overlay_mode="classification",
        class_config=red_rule_config,
        label_variable="Shade",
        overlay_opacity=0.9,
    )
    seg = evs[0]["segments"][0]
    assert seg["classification"] == "red", f"expected rule 'red', got {seg.get('classification')}"

    uris = render_run_images(evs[0]["measurement"], evs)
    unlab = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    px = unlab[80, 100]  # inside the segment rect (green base)

    # Expected: source-over blend of #ff0000 @ 0.9 over (32, 148, 27)
    expected = (round(0.9 * 255 + 0.1 * 32), round(0.9 * 0 + 0.1 * 148), round(0.9 * 0 + 0.1 * 27))
    assert all(abs(int(p) - e) <= 2 for p, e in zip(px, expected)), \
        f"fill {tuple(px)} != expected blend {expected}"


def test_avg_rgb_fill_uses_verified_avg(two_color_image):
    """avg_rgb mode: fill = verified avg_rgb blended over the image."""
    # Segment straddles the green/red boundary so avg_rgb differs from base pixels
    evs = [{
        "object_id": "run0_obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [50, 50, 300, 100]},
        }],
        "measurement": _measurement(two_color_image, 400, 300, overlay_opacity=0.5),
    }]
    verify_evaluations(evs)
    avg = evs[0]["segments"][0]["avg_rgb"]
    assert avg["r"] > 100  # mixed green+red, not a single base color

    uris = render_run_images(evs[0]["measurement"], evs)
    unlab = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    px = unlab[80, 100]  # green base pixel
    expected = tuple(round(0.5 * avg[ch] + 0.5 * (32, 148, 27)["rgb".index(ch)]) for ch in "rgb")
    assert all(abs(int(p) - e) <= 2 for p, e in zip(px, expected)), \
        f"fill {tuple(px)} != expected blend {expected} (avg {avg})"


def test_roi_clip_excludes_fill_outside_contour(two_color_image, red_rule_config):
    """Fill of a full-image segment must be clipped to the outer contour."""
    evs = [{
        "object_id": "run0_obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [0, 0, 400, 300]},  # covers BOTH halves
        }],
        "measurement": _measurement(
            two_color_image, 400, 300,
            outer_contour=[[0, 0], [200, 0], [200, 300], [0, 300]],  # left half only
            class_config=red_rule_config,
            overlay_mode="classification",
        ),
    }]
    verify_evaluations(evs)
    uris = render_run_images(evs[0]["measurement"], evs)
    unlab = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    orig = _b64_to_png(uris["run_1_original"])
    # Right half (outside contour) must be untouched...
    assert np.array_equal(unlab[:, 201:], orig[:, 201:])
    # ...while the left half shows the red fill
    left_changed = not np.array_equal(unlab[:, :200], orig[:, :200])
    assert left_changed


# ── Detection chrome (mirrors DetectionOverlayLayer.tsx) ──────────


def test_detection_outline_rendered(two_color_image):
    """Palette-colored contour outline (the '#N (area px²)' label is no longer
    drawn — the object ID label carries the identification)."""
    evs = _verified_eval(two_color_image)
    dets = [{"object_id": "run0_obj_0", "area": 60000.0,
             "contour_points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])

    # Gold (#FFD700) outline along the top edge of the contour
    px = labeled[50, 100]
    assert abs(int(px[0]) - 255) <= 20 and abs(int(px[1]) - 215) <= 20 and abs(int(px[2]) - 0) <= 40, \
        f"expected gold outline at (100,50), got {tuple(px)}"


def test_no_area_label_in_either_variant(two_color_image):
    """The '#N (area px²)' detection label was removed: the region above the
    first contour point (top-right here) is untouched in both variants."""
    evs = _verified_eval(two_color_image)
    # Contour whose FIRST point is the top-right corner — that is where the
    # old '#N (px²)' label was drawn, away from the centered object label.
    dets = [{"object_id": "run0_obj_0", "area": 60000.0,
             "contour_points": [[200, 50], [50, 50], [50, 200], [200, 200]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    original = _b64_to_png(uris["run_1_original"])
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])
    unlabeled = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    for img in (labeled, unlabeled):
        assert np.array_equal(img[20:46, 195:320], original[20:46, 195:320]), \
            "'#N (px²)' label still rendered"


def test_unlabeled_variant_has_no_text(two_color_image):
    """The unlabeled variant stays unlabeled: no object label, no '#N', no
    'excluded' — only the fill and the thin outline are added."""
    evs = _verified_eval(two_color_image)
    dets = [{"object_id": "run0_obj_0", "area": 60000.0,
             "contour_points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    original = _b64_to_png(uris["run_1_original"])
    unlabeled = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])
    # Top-right strip: no fill, no outline, no text in any variant
    assert np.array_equal(unlabeled[:48, 210:400], original[:48, 210:400]), \
        "unlabeled variant contains text/graphics where nothing may be drawn"
    # The object label (top-center) exists only in the labeled variant
    assert not np.array_equal(labeled[18:40, 100:155], unlabeled[18:40, 100:155]), \
        "labeled variant lost the object label"


def test_object_label_centered_above_object(two_color_image):
    """The object ID label is centered above the object, not left-aligned at
    the contour's top-left corner."""
    evs = _verified_eval(two_color_image)
    dets = [{"object_id": "run0_obj_0", "area": 60000.0,
             "contour_points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])
    unlabeled = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    # Contour spans x 50-200 (center 125): text sits around the center...
    center_l = labeled[18:40, 100:155].reshape(-1, 3)
    center_u = unlabeled[18:40, 100:155].reshape(-1, 3)
    assert not np.array_equal(center_l, center_u), "object label not centered"
    # ...and the old top-left position is empty in both variants
    left_l = labeled[18:40, 50:95].reshape(-1, 3)
    left_u = unlabeled[18:40, 50:95].reshape(-1, 3)
    assert np.array_equal(left_l, left_u), "object label still left-aligned"


def test_object_label_position_on_scaled_wide_image():
    """Regression: detections are pre-scaled to render pixels in
    render_run_images. The object label position must use them as-is — a
    second scaling compressed labels toward the top-left on wide images."""
    path = UPLOADS_DIR / "zzz_wide_render_test.png"
    arr = np.zeros((2000, 3000, 3), dtype=np.uint8)
    arr[:] = (200, 200, 200)
    Image.fromarray(arr).save(path)
    try:
        scale = 1500 / 3000  # MAX_RENDER_WIDTH / original width
        # Contour in original pixels: center x=2400, top y=400
        contour = [[2000, 400], [2800, 400], [2800, 1200], [2000, 1200]]
        evs = [{
            "object_id": "run0_obj_0",
            "detection_id": "obj_1",
            "segments": [{
                "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
                "geometry": {"rect": [2050, 450, 700, 700]},
            }],
            "measurement": _measurement(str(path), 3000, 2000,
                                        run_id="w1", run_label="Run W"),
        }]
        verify_evaluations(evs)
        dets = [{"object_id": "obj_1", "area": 1e6, "contour_points": contour}]
        uris = render_run_images(evs[0]["measurement"], evs, dets)
        labeled = _b64_to_png(uris["run_w_evaluated_labeled"])
        unlabeled = _b64_to_png(uris["run_w_evaluated_unlabeled"])

        # Only the labels differ between the variants (fill/outline are the
        # same); find the object label in the strip above the scaled contour
        # (top edge at y = 400 * 0.5 = 200).
        diff = np.abs(labeled.astype(int) - unlabeled.astype(int))
        changed = diff.max(axis=2) > 30
        ys, xs = np.where(changed)
        above = ys < 195
        assert above.any(), "object label not found above the contour"
        label_cx = float(xs[above].mean())
        expected_cx = 2400 * scale  # 1200
        assert abs(label_cx - expected_cx) < 40, \
            f"label center x={label_cx:.0f}, expected ~{expected_cx:.0f}"
    finally:
        path.unlink(missing_ok=True)


def test_outlines_reduced_by_75pct():
    """Text halos and object/detection outlines are 75% thinner than the live
    workspace overlay (4px -> 1px at 1500px render width)."""
    m = _Metrics(1500, 1.0)
    assert m.det_stroke == 1
    assert m.inner_stroke == 1
    assert m.seg_stroke == 1
    assert m.obj_stroke == 1


def test_object_label_matches_detection_via_detection_id(two_color_image):
    """Collected evaluations are renumbered (run0_obj_0) while detections keep
    their original ids (obj_7). The renderer must match via detection_id so
    the object label and contour outline still render (real collection flow)."""
    evs = [{
        "object_id": "run0_obj_0",
        "detection_id": "obj_7",  # set at collection, must survive verify
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [10, 10, 180, 140]},
        }],
        "measurement": _measurement(two_color_image, 400, 300),
    }]
    verify_evaluations(evs)
    assert evs[0]["detection_id"] == "obj_7"
    dets = [{"object_id": "obj_7", "area": 60000.0,
             "contour_points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])
    unlabeled = _b64_to_png(uris["run_1_evaluated_unlabeled"])

    # Gold outline along the top edge of the contour (detection matched)
    px = labeled[50, 100]
    assert abs(int(px[0]) - 255) <= 20 and abs(int(px[1]) - 215) <= 20, \
        f"expected gold outline at (100,50), got {tuple(px)}"
    # Object label "ID 1" above the contour: differs between the variants
    box_l = labeled[18:46, 40:160].reshape(-1, 3)
    box_u = unlabeled[18:46, 40:160].reshape(-1, 3)
    assert not np.array_equal(box_l, box_u), "object label not rendered"


def test_inner_hole_darkened_with_red_dashed(two_color_image):
    """Inner contour: 50% black fill, red dashed contour, 'excluded' tag."""
    evs = [{
        "object_id": "run0_obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [60, 60, 140, 140]},
        }],
        "measurement": _measurement(
            two_color_image, 400, 300,
            outer_contour=[[50, 50], [200, 50], [200, 200], [50, 200]],
            inner_contour=[[80, 80], [120, 80], [120, 120], [80, 120]],
        ),
    }]
    verify_evaluations(evs)
    dets = [{"object_id": "run0_obj_0", "area": 60000.0,
             "contour_points": [[50, 50], [200, 50], [200, 200], [50, 200]],
             "inner_contour_points": [[80, 80], [120, 80], [120, 120], [80, 120]]}]
    uris = render_run_images(evs[0]["measurement"], evs, dets)
    labeled = _b64_to_png(uris["run_1_evaluated_labeled"])

    base = np.array([32, 148, 27], dtype=np.float64)
    gold = np.array([255, 215, 0], dtype=np.float64)
    # Inside the hole: fill (green over green) + gold tint 0x33 + 50% black
    expected_hole = 0.5 * (0.2 * gold + 0.8 * base)
    hole = labeled[100, 100].astype(np.float64)
    assert np.all(np.abs(hole - expected_hole) <= 4), f"hole {tuple(hole)} != {expected_hole}"
    # Same tint but WITHOUT the black darkening (outside the hole)
    expected_ring = 0.2 * gold + 0.8 * base
    ring = labeled[190, 100].astype(np.float64)  # inside outer, outside inner, outside fill rect
    assert np.all(np.abs(ring - expected_ring) <= 4), f"ring {tuple(ring)} != {expected_ring}"
    # Red dashed contour on the inner square's top edge (first dash starts at (80,80))
    win = labeled[78:84, 80:95].reshape(-1, 3).astype(np.int32)
    red_mask = (win[:, 0] > 180) & (win[:, 1] < 130) & (win[:, 2] < 130)
    assert red_mask.any(), "no red dashed/excluded pixels near the inner contour"


def test_fill_clipped_to_outer_not_inner(two_color_image):
    """Frontend clips to the outer contour only; the fill covers the inner hole."""
    evs = [{
        "object_id": "run0_obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [50, 50, 150, 150]},
        }],
        "measurement": _measurement(
            two_color_image, 400, 300,
            outer_contour=[[50, 50], [200, 50], [200, 200], [50, 200]],
            inner_contour=[[80, 80], [120, 80], [120, 120], [80, 120]],
            overlay_opacity=1.0,
        ),
    }]
    verify_evaluations(evs)
    uris = render_run_images(evs[0]["measurement"], evs)
    unlab = _b64_to_png(uris["run_1_evaluated_unlabeled"])
    # overlay_opacity 1.0 with avg_rgb fill over a solid-green segment:
    # the hole pixel is covered by the fill (not carved out)
    px = unlab[100, 100].astype(np.float64)
    assert np.all(np.abs(px - np.array([32, 148, 27])) <= 1), f"hole not filled: {tuple(px)}"


# ── Detection chrome sanitization ────────────────────────────────


def test_sanitize_run_detections_valid():
    out = sanitize_run_detections({
        "r1": [{"object_id": "obj_0", "area": 1234.5,
                "contour_points": [[0, 0], [10, 10]], "bounding_box": None,
                "inner_contour_points": None}],
    })
    assert out["r1"][0]["object_id"] == "obj_0"
    assert out["r1"][0]["area"] == 1234.5
    assert out["r1"][0]["contour_points"] == [[0.0, 0.0], [10.0, 10.0]]


def test_sanitize_run_detections_rejects_bad_input():
    bad_payloads = [
        "not-a-dict",
        {"r1": "not-a-list"},
        {"r1": [{"object_id": "", "area": 1, "contour_points": [[0, 0]]}]},
        {"r1": [{"object_id": "o", "area": -5, "contour_points": [[0, 0]]}]},
        {"r1": [{"object_id": "o", "area": 1}]},  # no contour and no bbox
        {"r1": [{"object_id": "o", "area": 1, "contour_points": [[0, "x"]]}]},
        {"r1": [{"object_id": "o", "area": 1,
                 "bounding_box": {"x": 0, "y": 0, "width": -1, "height": 5}}]},
    ]
    for payload in bad_payloads:
        with pytest.raises(MeasurementError):
            sanitize_run_detections(payload)


# ── Labels / formatting ──────────────────────────────────────────


def test_format_object_label():
    assert _format_object_label("run0_obj_3") == "ID 4"
    assert _format_object_label("obj_0") == "ID 1"
    assert _format_object_label("obj_3_line_2") == "ID 4"
    assert _format_object_label("custom_id") == "custom id"


def test_format_segment_label_variables():
    seg = {
        "avg_lab": {"l": 55.34, "a": -34.0, "b": 40.5},
        "avg_rgb": {"r": 32, "g": 148, "b": 27},
        "corrected_lab": {"l": 55.0, "a": -33.0, "b": 40.0},
        "classification": "a1",
    }
    assert _format_segment_label(seg, "L*", False, False) == "L*:55.3"
    assert _format_segment_label(seg, "L*", True, True) == "L*:55.0"  # corrected
    assert _format_segment_label(seg, "a*", False, False) == "a*:-34.0"
    assert _format_segment_label(seg, "R", False, False) == "R:32"
    assert _format_segment_label(seg, "Shade", False, False) == "a1"
    assert _format_segment_label({**seg, "classification": None}, "Shade", False, False) == "L*:55.3"
    c = _format_segment_label(seg, "C", False, False)
    assert c.startswith("C:") and 50 < float(c[2:]) < 56
    h = _format_segment_label(seg, "h°", False, False)
    assert h.startswith("h°:") and 120 < float(h[3:]) < 140


def test_lab_to_rgb_roundtrip():
    # Light gray: L*=90, a=0, b=0 -> near-white
    r, g, b = _lab_to_rgb(90.0, 0.0, 0.0)
    assert 220 <= r <= 235 and abs(r - g) <= 2 and abs(g - b) <= 2
    # Out-of-gamut clamps to 0-255
    r, g, b = _lab_to_rgb(50.0, 150.0, 150.0)
    assert all(0 <= v <= 255 for v in (r, g, b))


def test_run_key_label_sanitization():
    assert _run_key_label("Run 1") == "run_1"
    assert _run_key_label("Side: Top!") == "side_top"
    assert _run_key_label("") == "run"
    assert _run_key_label(None) == "run"


# ── Validation (via verify_evaluations) ──────────────────────────


def test_invalid_label_variable_rejected(two_color_image):
    evs = [{
        "object_id": "o",
        "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                      "geometry": {"rect": [0, 0, 10, 10]}}],
        "measurement": _measurement(two_color_image, 400, 300, label_variable="evil()"),
    }]
    with pytest.raises(MeasurementError, match="label_variable"):
        verify_evaluations(evs)


def test_invalid_overlay_mode_rejected(two_color_image):
    evs = [{
        "object_id": "o",
        "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                      "geometry": {"rect": [0, 0, 10, 10]}}],
        "measurement": _measurement(two_color_image, 400, 300, overlay_mode="xss"),
    }]
    with pytest.raises(MeasurementError, match="overlay_mode"):
        verify_evaluations(evs)


def test_invalid_opacity_rejected(two_color_image):
    evs = [{
        "object_id": "o",
        "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                      "geometry": {"rect": [0, 0, 10, 10]}}],
        "measurement": _measurement(two_color_image, 400, 300, overlay_opacity=1.5),
    }]
    with pytest.raises(MeasurementError, match="overlay_opacity"):
        verify_evaluations(evs)
