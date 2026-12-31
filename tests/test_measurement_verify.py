"""
Tests for server-side measurement verification (reports/measurement_verify.py).

Guarantees the backend can recompute every segment measurement from the stored
source image, with exact parity to the client algorithm (frontend/utils/evaluation.ts
+ color.ts + geometry.ts):
  - vectorized sRGB->LAB/HSL matches scalar reference
  - point-in-polygon / polygon area parity
  - condition evaluator (Pratt parser port) parity incl. client quirks
  - end-to-end verify_evaluations: sampling, ROI clipping, LUT, classification
  - forged client values are replaced; invalid payloads are rejected
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from reports.measurement_verify import (
    MeasurementError,
    _eval_condition,
    _points_in_polygon,
    _polygon_area,
    _srgb_to_hsl,
    _srgb_to_lab,
    verify_evaluations,
)
from reports.statistics import compute_section_histograms, evaluation_run_label

UPLOADS_DIR = Path(__file__).parent.parent / "data" / "uploads"
CLASSIFICATIONS_DIR = Path(__file__).parent.parent / "config" / "classifications"


# ── Independent scalar references (different code paths) ─────────


def ref_lab(r: int, g: int, b: int):
    def lin(c):
        c /= 255
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    rl, gl, bl = lin(r), lin(g), lin(b)
    x = rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375
    y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750
    z = rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041
    d3 = (6 / 29) ** 3

    def ff(t, ref):
        t /= ref
        return t ** (1 / 3) if t > d3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = ff(x, 0.95047), ff(y, 1.0), ff(z, 1.08883)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def ref_rgb_to_hsl(r: int, g: int, b: int):
    r /= 255
    g /= 255
    b /= 255
    mx, mn = max(r, g, b), min(r, g, b)
    h = s = 0.0
    l = (mx + mn) / 2
    if mx != mn:
        d = mx - mn
        s = d / (2 - mx - mn) if l > 0.5 else d / (mx + mn)
        if mx == r:
            h = ((g - b) / d + (6 if g < b else 0)) / 6
        elif mx == g:
            h = ((b - r) / d + 2) / 6
        else:
            h = ((r - g) / d + 4) / 6
    return round(h * 360), round(s * 100), round(l * 100)


# ── Color transform parity ───────────────────────────────────────


def test_lab_vectorized_matches_scalar_reference():
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(50, 60, 3), dtype=np.uint8)
    lab = _srgb_to_lab(rgb)
    for (i, j) in [(3, 7), (25, 30), (49, 59)]:
        r, g, b = rgb[i, j].tolist()
        Lr, ar, br = ref_lab(r, g, b)
        L, a, bv = lab[i * 60 + j].tolist()
        assert abs(L - Lr) < 1e-9 and abs(a - ar) < 1e-9 and abs(bv - br) < 1e-9


def test_hsl_vectorized_matches_scalar_reference():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    # include achromatic + tie cases explicitly
    rgb[0, 0] = (200, 200, 200)
    rgb[0, 1] = (0, 0, 0)
    rgb[0, 2] = (10, 30, 10)
    rgb[0, 3] = (30, 10, 10)
    rgb[0, 4] = (50, 50, 10)   # r==g tie
    rgb[0, 5] = (10, 50, 50)   # g==b tie
    rgb[0, 6] = (50, 10, 50)   # r==b tie
    hsl = _srgb_to_hsl(rgb)
    assert np.isfinite(hsl).all()
    for idx in range(7):
        r, g, b = rgb[0, idx].tolist()
        exp = ref_rgb_to_hsl(r, g, b)
        assert hsl[idx].tolist() == list(exp), f"pixel {(r, g, b)}: {hsl[idx].tolist()} != {exp}"


def test_hsl_achromatic_no_nan():
    rgb = np.array([[[200, 200, 200], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    hsl = _srgb_to_hsl(rgb)
    assert np.isfinite(hsl).all()
    assert (hsl[:, 0] == 0).all() and (hsl[:, 1] == 0).all()


# ── Geometry parity ──────────────────────────────────────────────


def test_point_in_polygon():
    sq = [[0, 0], [10, 0], [10, 10], [0, 10]]
    res = _points_in_polygon(np.array([[5, 5], [15, 5], [-1, 5]]), sq)
    assert res.tolist() == [True, False, False]
    tri = [[0, 0], [10, 0], [5, 10]]
    res = _points_in_polygon(np.array([[1, 8], [5, 5]]), tri)
    assert res.tolist() == [False, True]


def test_polygon_area():
    assert abs(_polygon_area([[0, 0], [10, 0], [10, 10], [0, 10]]) - 100.0) < 1e-9
    assert abs(_polygon_area([[0, 0], [4, 0], [0, 3]]) - 6.0) < 1e-9


# ── Condition evaluator parity ───────────────────────────────────

VARS = {
    "L_star": 55.0, "a_star": -34.0, "b_star": 40.5,
    "lab_l": 55.0, "lab_a": -34.0, "lab_b": 40.5,
    "ch_c": 52.9, "ch_h": 130.0,
    "rgb_r": 32, "rgb_g": 148, "rgb_b": 27,
}


def test_condition_real_rule():
    assert _eval_condition("L* >= 52.5 && L* <= 57.5 && ch_h >= 126.5 && ch_h <= 133.5", VARS)


@pytest.mark.parametrize("expr", [
    "L* >= 58",
    "0 && (L* > 100)",
    "L* / 0 > 1",        # division by zero -> False (client parity)
    "nope > 1",          # unknown variable -> False (client parity)
    "L* > 1; rm -rf /",  # bad char -> False
    "-a* >= 34",         # parses as -(a* >= 34) in BOTH client and server
])
def test_condition_false_cases(expr):
    assert not _eval_condition(expr, VARS)


@pytest.mark.parametrize("expr", [
    "1 || (L* > 100)",
    "L* / 2 == 27.5",
    "(-a*) >= 34",
    "(L* - 55) == 0.0",
    "ch_c > 50 && lab_b > 40",
])
def test_condition_true_cases(expr):
    assert _eval_condition(expr, VARS)


# ── End-to-end verification ──────────────────────────────────────


@pytest.fixture()
def solid_image():
    """400x300 image: left half IEC green, right half red-ish."""
    path = UPLOADS_DIR / "zzz_verify_test.png"
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, :200] = (32, 148, 27)
    arr[:, 200:] = (200, 60, 90)
    Image.fromarray(arr).save(path)
    yield path, arr
    path.unlink(missing_ok=True)


@pytest.fixture()
def temp_class_config():
    path = CLASSIFICATIONS_DIR / "zzz_verify_test.json"
    path.write_text(json.dumps({
        "name": "verify",
        "description": "test",
        "rules": [
            {"id": "r1", "name": "bright", "conditions": "lab_l >= 60", "color": "#fff", "opacity": 0.5, "priority": 0},
            {"id": "r2", "name": "dark", "conditions": "lab_l < 60", "color": "#000", "opacity": 0.5, "priority": 1},
        ],
    }))
    yield "zzz_verify_test"
    path.unlink(missing_ok=True)


def _measurement(path, w, h, **overrides):
    m = {
        "image_path": str(path), "width": w, "height": h, "max_mp": None,
        "lut_id": None, "class_config": None,
        "outer_contour": None, "inner_contour": None,
    }
    m.update(overrides)
    return m


def test_verify_replaces_forged_values(solid_image, temp_class_config):
    path, arr = solid_image
    left_lab = _srgb_to_lab(arr[150, 150].reshape(1, 3))[0].tolist()

    evs = [{
        "object_id": "obj_0",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "classification": "forged", "geometry": {"rect": [10, 10, 180, 280]},
        }],
        "measurement": _measurement(path, 400, 300, class_config=temp_class_config),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    assert abs(seg["avg_lab"]["l"] - left_lab[0]) < 0.06
    assert seg["area"] == 180 * 280
    assert seg["classification"] in ("bright", "dark")
    assert seg["classification"] != "forged"


def test_verify_polygon_segment(solid_image):
    path, arr = solid_image
    right_lab = _srgb_to_lab(arr[150, 300].reshape(1, 3))[0].tolist()

    evs = [{
        "object_id": "obj_1",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"polygon": [[210, 110], [390, 110], [390, 290], [210, 290]]},
        }],
        "measurement": _measurement(path, 400, 300),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    assert abs(seg["avg_lab"]["l"] - right_lab[0]) < 0.06
    assert abs(seg["area"] - 180 * 180) < 1
    assert "classification" not in seg  # no config -> client cannot invent labels


def test_verify_outer_contour_clips(solid_image):
    path, arr = solid_image
    left_lab = _srgb_to_lab(arr[150, 50].reshape(1, 3))[0].tolist()

    evs = [{
        "object_id": "obj_2",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"rect": [0, 0, 400, 300]},
        }],
        "measurement": _measurement(path, 400, 300,
                                    outer_contour=[[0, 0], [100, 0], [100, 300], [0, 300]]),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    assert seg["area"] == 100 * 300
    assert abs(seg["avg_lab"]["l"] - left_lab[0]) < 0.06


def test_verify_inner_contour_hole(solid_image):
    path, _ = solid_image
    evs = [{
        "object_id": "obj_3",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"rect": [0, 140, 200, 20]},
        }],
        "measurement": _measurement(path, 400, 300,
                                    inner_contour=[[90, 140], [110, 140], [110, 160], [90, 160]]),
    }]
    verify_evaluations(evs)
    assert evs[0]["segments"][0]["area"] == 200 * 20 - 20 * 20


def test_verify_preserves_run_tags_and_enables_per_run_histograms(solid_image):
    """End-to-end: the collected run's collector tags survive verify_evaluations
    (which normalizes the measurement block) and drive the per-run histogram
    labels, so the report keeps runs distinguishable (e.g. side top vs bottom).
    """
    from reports.models import ReportGroup
    path, _ = solid_image
    evs = [
        {
            "object_id": "run0_obj_0",
            "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [10, 10, 100, 100]}}],
            "measurement": _measurement(path, 400, 300,
                                        run_id="entry_a", run_label="Run 1"),
            "tags": [{"key": "side", "value": "top"}],
        },
        {
            "object_id": "run1_obj_0",
            "segments": [{"area": 999, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [210, 10, 100, 100]}}],
            "measurement": _measurement(path, 400, 300,
                                        run_id="entry_b", run_label="Run 2"),
            "tags": [{"key": "side", "value": "bottom"}],
        },
    ]
    verify_evaluations(evs)
    # verify_evaluations rewrites the measurement block but must keep the tags
    assert evs[0]["tags"] == [{"key": "side", "value": "top"}]
    assert evs[0]["measurement"]["run_label"] == "Run 1"
    assert evaluation_run_label(evs[0]) == "Run 1 (side: top)"

    group = ReportGroup(
        id="all", label="All Objects", tags={},
        evaluation_ids=[e["object_id"] for e in evs],
        evaluations=evs, detections=[],
    )
    result = compute_section_histograms([group], "L*", "aggregated", 3)
    assert [r["label"] for r in result] == [
        "Run 1 (side: top)", "Run 2 (side: bottom)", "All Objects",
    ]


def test_verify_lut_correction(solid_image):
    path, _ = solid_image
    from calibration.lut_manager import get_lut_manager
    luts = [l for l in get_lut_manager().list_luts() if l.get("id")]
    if not luts:
        pytest.skip("no LUT available")
    lut_id = luts[0]["id"]

    evs = [{
        "object_id": "obj_0",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"rect": [10, 10, 180, 280]},
        }],
        "measurement": _measurement(path, 400, 300, lut_id=lut_id),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    assert "corrected_lab" in seg
    assert seg["corrected_lab"] != seg["avg_lab"]


def test_verify_lut_applied_to_image_skips_correction(solid_image):
    """When the measurement image was already LUT-converted (flag set),
    verify must NOT re-apply the LUT per segment — corrected_lab stays equal
    to the resampled avg_lab instead of being shifted again (double-correct)."""
    from calibration.lut_manager import get_lut_manager

    path, _ = solid_image
    mgr = get_lut_manager()
    n = 16
    lut = {
        "resolution": n,
        "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
        "deltas": [[15.0, 0.0, 0.0]] * (n ** 3),
    }
    lut_id = mgr.save_lut(lut, colorchecker_type="test_24", user_name="verify_skip")
    try:
        # Baseline (flag off): the LUT shifts corrected_lab away from avg_lab
        base = [{
            "object_id": "obj_0",
            "segments": [{
                "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
                "geometry": {"rect": [10, 10, 180, 280]},
            }],
            "measurement": _measurement(path, 400, 300, lut_id=lut_id),
        }]
        verify_evaluations(base)
        base_seg = base[0]["segments"][0]
        assert base_seg["corrected_lab"]["l"] - base_seg["avg_lab"]["l"] > 10

        # Flag set: no shift — corrected_lab == resampled avg_lab
        evs = [{
            "object_id": "obj_0",
            "segments": [{
                "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
                "geometry": {"rect": [10, 10, 180, 280]},
            }],
            "measurement": _measurement(path, 400, 300, lut_id=lut_id,
                                        lut_applied_to_image=True),
        }]
        verify_evaluations(evs)
        seg = evs[0]["segments"][0]
        assert seg["corrected_lab"] == {
            "l": base_seg["avg_lab"]["l"],
            "a": base_seg["avg_lab"]["a"],
            "b": base_seg["avg_lab"]["b"],
        }
    finally:
        mgr.delete_lut(lut_id)


def test_verify_lut_applied_to_image_invalid_type(solid_image):
    path, _ = solid_image
    evs = [{
        "object_id": "obj_0",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"rect": [10, 10, 180, 280]},
        }],
        "measurement": _measurement(path, 400, 300, lut_applied_to_image="yes"),
    }]
    with pytest.raises(MeasurementError):
        verify_evaluations(evs)


def test_verify_max_mp_scaling(solid_image):
    path, arr = solid_image
    left_lab = _srgb_to_lab(arr[150, 100].reshape(1, 3))[0].tolist()

    evs = [{
        "object_id": "obj_0",
        "segments": [{
            "area": 999, "avg_lab": {"l": 1.0, "a": 1.0, "b": 1.0},
            "geometry": {"rect": [10, 10, 180, 280]},
        }],
        "measurement": _measurement(path, 400, 300, max_mp=0.02),
    }]
    verify_evaluations(evs)
    seg = evs[0]["segments"][0]
    assert 0 < seg["area"] < 180 * 280
    assert abs(seg["avg_lab"]["l"] - left_lab[0]) < 0.5


def test_verify_pixel_exact_parity_gradient():
    """Server sampling must match a scalar port of the client algorithm."""
    gw, gh = 60, 40
    garr = np.zeros((gh, gw, 3), dtype=np.uint8)
    for yy in range(gh):
        for xx in range(gw):
            garr[yy, xx] = (int(255 * xx / (gw - 1)), int(255 * yy / (gh - 1)), (xx * 7 + yy * 13) % 256)
    path = UPLOADS_DIR / "zzz_verify_grad.png"
    Image.fromarray(garr).save(path)
    try:
        garr = np.asarray(Image.open(path).convert("RGB"))
    finally:
        pass

    # Scalar port of calculateSegmentStats (rect, no ROI, full image)
    rs = gs = bs = 0.0
    hs = ssum = lsum = 0.0
    labs = []
    for yy in range(gh):
        for xx in range(gw):
            r, g, b = (int(v) for v in garr[yy, xx])
            rs += r
            gs += g
            bs += b
            h, s, l = ref_rgb_to_hsl(r, g, b)
            hs += h
            ssum += s
            lsum += l
            labs.append(ref_lab(r, g, b))
    cnt = gw * gh

    evs = [{
        "object_id": "obj_0",
        "segments": [{
            "area": 1, "avg_lab": {"l": 0, "a": 0, "b": 0},
            "geometry": {"rect": [0, 0, gw, gh]},
        }],
        "measurement": _measurement(path, gw, gh),
    }]
    try:
        verify_evaluations(evs)
        seg = evs[0]["segments"][0]
    finally:
        path.unlink(missing_ok=True)

    assert seg["area"] == cnt
    for ch in "rgb":
        exp = {"r": rs, "g": gs, "b": bs}[ch] / cnt
        assert abs(seg["avg_rgb"][ch] - round(exp)) <= 1
    for ch, total in zip("hsl", (hs, ssum, lsum)):
        assert abs(seg["avg_hsl"][ch] - round(total / cnt)) <= 1
    for ch, idx in zip("lab", (0, 1, 2)):
        exp = round(sum(p[idx] for p in labs) / cnt * 10) / 10
        assert abs(seg["avg_lab"][ch] - exp) <= 0.1


# ── Error cases ──────────────────────────────────────────────────


def test_verify_missing_measurement_block(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="measurement"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1}}],
        }])


def test_verify_missing_image(solid_image):
    path, _ = solid_image
    missing = UPLOADS_DIR / "zzz_missing_file.png"
    with pytest.raises(MeasurementError, match="no longer exists"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(missing, 400, 300),
        }])


def test_verify_path_traversal_blocked(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="not an accessible upload"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(Path("/etc/hostname"), 400, 300),
        }])


def test_verify_size_mismatch(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="size"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(path, 401, 300),
        }])


def test_verify_invalid_class_config_rejected(solid_image):
    """Display names (spaces/parens) are not valid config IDs."""
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="classification config"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(path, 400, 300, class_config="IEC60350 Brown Shades (D65 di:8°)"),
        }])


def test_verify_missing_class_config_rejected(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="not found"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(path, 400, 300, class_config="zzz_no_such_config"),
        }])


def test_verify_missing_lut_rejected(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="LUT .* not found"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10, 10]}}],
            "measurement": _measurement(path, 400, 300, lut_id="zzz_no_such_lut"),
        }])


def test_verify_bad_geometry(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="rect"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"rect": [0, 0, 10]}}],
            "measurement": _measurement(path, 400, 300),
        }])


def test_verify_non_finite_point(solid_image):
    path, _ = solid_image
    with pytest.raises(MeasurementError, match="finite"):
        verify_evaluations([{
            "object_id": "o",
            "segments": [{"area": 1, "avg_lab": {"l": 1, "a": 1, "b": 1},
                          "geometry": {"polygon": [[0, 0], [float("nan"), 0], [1, 1]]}}],
            "measurement": _measurement(path, 400, 300),
        }])
