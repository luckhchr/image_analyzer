"""
Tests for the report data package (ZIP export) + supporting pieces:
  - LUT calibration chart image persistence (save/retrieve/delete)
  - render_run_image_bytes (full-resolution PNG bytes)
  - build_measurements_csv (server-side CSV of verified segment data)
  - POST /api/v1/reports/data-package (end-to-end ZIP assembly)
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from reports.csv_export import build_measurements_csv

UPLOADS_DIR = Path(__file__).parent.parent / "data" / "uploads"


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def client():
    from backend.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def auth_cookies(client):
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin123"},
    )
    assert resp.status_code == 200, f"Login failed: {resp.text}"
    return client.cookies


@pytest.fixture()
def solid_image():
    """120x80 image: left half IEC green, right half red-ish."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOADS_DIR / "zzz_datapkg_test.png"
    arr = np.zeros((80, 120, 3), dtype=np.uint8)
    arr[:, :60] = (32, 148, 27)
    arr[:, 60:] = (200, 60, 90)
    Image.fromarray(arr).save(path)
    yield path, arr
    path.unlink(missing_ok=True)
    for f in UPLOADS_DIR.glob("zzz_datapkg_test__lut_*.png"):
        f.unlink(missing_ok=True)


def _make_lut(shift=(1.5, -1.0, 0.5)):
    n = 16
    return {
        "resolution": n,
        "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
        "deltas": [list(shift)] * (n ** 3),
    }


@pytest.fixture()
def temp_lut():
    from calibration.lut_manager import get_lut_manager
    mgr = get_lut_manager()
    lut_id = mgr.save_lut(_make_lut(), colorchecker_type="test_24", user_name="datapkg")
    yield lut_id
    mgr.delete_lut(lut_id)


# ── LUT calibration chart image ───────────────────────────────────


class TestLutChartImage:
    def test_chart_saved_and_retrieved(self, solid_image):
        from calibration.lut_manager import get_lut_manager
        path, _ = solid_image
        mgr = get_lut_manager()
        lut_id = mgr.save_lut(
            _make_lut(), colorchecker_type="test_24",
            user_name="chart", calibration_image_path=str(path),
        )
        try:
            chart = mgr.get_lut_chart_image(lut_id)
            assert chart is not None and chart.is_file()
            meta = mgr.load_lut(lut_id)["metadata"]
            assert meta.get("calibration_image") == chart.name
        finally:
            mgr.delete_lut(lut_id)
        # After delete the chart is gone too.
        assert mgr.get_lut_chart_image(lut_id) is None

    def test_no_chart_when_not_provided(self):
        from calibration.lut_manager import get_lut_manager
        mgr = get_lut_manager()
        lut_id = mgr.save_lut(_make_lut(), colorchecker_type="test_24", user_name="nochart")
        try:
            assert mgr.get_lut_chart_image(lut_id) is None
        finally:
            mgr.delete_lut(lut_id)

    def test_missing_source_degrades_gracefully(self):
        from calibration.lut_manager import get_lut_manager
        mgr = get_lut_manager()
        missing = UPLOADS_DIR / "zzz_does_not_exist_chart.png"
        lut_id = mgr.save_lut(
            _make_lut(), colorchecker_type="test_24",
            user_name="missingchart", calibration_image_path=str(missing),
        )
        try:
            assert mgr.get_lut_chart_image(lut_id) is None
            assert "calibration_image" not in mgr.load_lut(lut_id)["metadata"]
        finally:
            mgr.delete_lut(lut_id)


# ── render_run_image_bytes ────────────────────────────────────────


class TestRenderRunImageBytes:
    def test_full_resolution_png_bytes(self, solid_image):
        from reports.image_render import render_run_image_bytes
        path, _ = solid_image
        m = {
            "image_path": str(path), "width": 120, "height": 80, "max_mp": None,
            "lut_id": None, "lut_applied_to_image": False,
            "overlay_mode": "avg_rgb", "overlay_opacity": 0.5,
            "show_corrected": False, "label_variable": "L*",
            "run_id": "r1", "run_label": "Run 1",
            "class_config": None, "outer_contour": None, "inner_contour": None,
        }
        evs = [{
            "object_id": "run0_obj_0",
            "segments": [{
                "avg_lab": {"l": 50, "a": 10, "b": -20},
                "avg_rgb": {"r": 32, "g": 148, "b": 27},
                "area": 100, "geometry": {"rect": [5, 5, 50, 70]},
            }],
            "measurement": m,
        }]
        result = render_run_image_bytes(m, evs, None, max_width=None)
        assert any(k.endswith("_original") for k in result)
        assert any(k.endswith("_evaluated_unlabeled") for k in result)
        assert any(k.endswith("_evaluated_labeled") for k in result)
        for k, v in result.items():
            assert isinstance(v, bytes)
            assert v[:8] == b"\x89PNG\r\n\x1a\n", f"{k} is not a PNG"
        orig_key = next(k for k in result if k.endswith("_original"))
        orig = Image.open(io.BytesIO(result[orig_key]))
        assert orig.size == (120, 80), "full-resolution render must keep source size"


# ── CSV builder ───────────────────────────────────────────────────


class TestCsvBuilder:
    def test_rect_and_polygon_rows(self):
        evs = [{
            "object_id": "run0_obj_0",
            "detection_id": "det_0",
            "segments": [
                {
                    "area": 100, "nominal_area": 110,
                    "avg_rgb": {"r": 1, "g": 2, "b": 3},
                    "avg_lab": {"l": 50.5, "a": 10.1, "b": -20.3},
                    "avg_hsl": {"h": 120, "s": 50, "l": 40},
                    "corrected_lab": {"l": 55.0, "a": 12.0, "b": -18.0},
                    "classification": "shade1",
                    "geometry": {"rect": [10, 20, 100, 50]},
                },
                {
                    "area": 200,
                    "avg_rgb": {"r": 4, "g": 5, "b": 6},
                    "avg_lab": {"l": 60.0, "a": 5.0, "b": 5.0},
                    "avg_hsl": {"h": 10, "s": 10, "l": 50},
                    "geometry": {"polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]},
                },
            ],
            "measurement": {
                "run_id": "r1", "run_label": "Run 1",
                "lut_id": "L", "lut_applied_to_image": False,
            },
        }]
        run_detections = {"r1": [{
            "object_id": "det_0", "area": 5000,
            "bounding_box": {"x": 1, "y": 2, "width": 30, "height": 40},
        }]}

        csv_text = build_measurements_csv(evs, run_detections)
        import csv as _csv
        rows = list(_csv.reader(io.StringIO(csv_text)))
        header = rows[0]
        assert header[0] == "run_id" and header[1] == "run_label"
        assert len(rows) == 3  # header + 2 segments

        d0 = dict(zip(header, rows[1]))
        assert d0["object_id"] == "run0_obj_0"
        assert d0["detection_id"] == "det_0"
        assert d0["lut_id"] == "L"
        assert d0["lut_applied_to_image"] == "False"
        assert d0["raw_l_star"] == "50.5"
        assert d0["corrected_l_star"] == "55.0"
        assert d0["classification"] == "shade1"
        assert d0["geom_type"] == "rect"
        assert float(d0["geom_bbox_x"]) == 10.0 and float(d0["geom_bbox_w"]) == 100.0
        assert float(d0["det_area_px"]) == 5000.0

        d1 = dict(zip(header, rows[2]))
        assert d1["geom_type"] == "polygon"
        assert d1["geom_point_count"] == "4"
        assert d1["corrected_l_star"] == ""  # no corrected value on this segment

    def test_empty_evaluations_header_only(self):
        csv_text = build_measurements_csv([], {})
        import csv as _csv
        rows = list(_csv.reader(io.StringIO(csv_text)))
        assert len(rows) == 1  # header only


# ── Data package endpoint ─────────────────────────────────────────


def _payload(path, w, h, lut_id, include=None, tags=None):
    return {
        "templateId": "default",
        "sessionId": "session_datapkg",
        "evaluations": [{
            "object_id": "run0_obj_0",
            "segments": [{
                "area": 0, "avg_lab": {"l": 0, "a": 0, "b": 0},
                "geometry": {"rect": [5, 5, 50, 70]},
            }],
            "measurement": {
                "image_path": str(path), "width": w, "height": h, "max_mp": None,
                "lut_id": lut_id, "lut_applied_to_image": False,
                "run_id": "entry_a", "run_label": "Run 1",
            },
            "tags": tags if tags is not None else [{"key": "side", "value": "top"}],
        }],
        "run_detections": {
            "entry_a": [{
                "object_id": "run0_obj_0", "area": 1000,
                "bounding_box": {"x": 5, "y": 5, "width": 50, "height": 70},
            }]
        },
        "include": include or {
            "originals": True, "corrected": True,
            "overlays_labeled": True, "overlays_unlabeled": True,
            "lut": True, "csv": True,
        },
    }


class TestDataPackageEndpoint:
    def test_full_package(self, client, auth_cookies, solid_image, temp_lut):
        path, _ = solid_image
        resp = client.post(
            "/api/v1/reports/data-package",
            json=_payload(path, 120, 80, temp_lut),
            cookies=auth_cookies,
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/zip"
        assert "attachment" in resp.headers.get("content-disposition", "")

        zf = zipfile.ZipFile(io.BytesIO(resp.content))
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "measurements/measurements.csv" in names
        assert any(n.startswith("originals/") for n in names)
        assert any(n.startswith("corrected/") for n in names)
        assert any(n.startswith("overlays/") and n.endswith("_labeled.png") for n in names)
        assert any(n.startswith("overlays/") and n.endswith("_unlabeled.png") for n in names)
        assert f"lut/{temp_lut}.json" in names

        # manifest is well-formed and references the run + LUT
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["runs"][0]["lut_id"] == temp_lut
        assert manifest["runs"][0]["objects"] == 1
        assert manifest["runs"][0]["original"].startswith("originals/")
        assert any(l["id"] == temp_lut for l in manifest["luts"])
        assert sorted(manifest["files"]) == sorted(names)

        # CSV has a header + one verified segment row
        csv_text = zf.read("measurements/measurements.csv").decode()
        lines = [ln for ln in csv_text.strip().split("\n") if ln]
        assert len(lines) == 2
        # The original bytes must be a decodable image.
        orig_name = manifest["runs"][0]["original"]
        orig = Image.open(io.BytesIO(zf.read(orig_name)))
        assert orig.size == (120, 80)

    def test_respects_include_flags(self, client, auth_cookies, solid_image, temp_lut):
        path, _ = solid_image
        include = {
            "originals": True, "corrected": False,
            "overlays_labeled": False, "overlays_unlabeled": False,
            "lut": False, "csv": False,
        }
        resp = client.post(
            "/api/v1/reports/data-package",
            json=_payload(path, 120, 80, temp_lut, include=include),
            cookies=auth_cookies,
        )
        assert resp.status_code == 200, resp.text
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
        names = set(zf.namelist())
        assert any(n.startswith("originals/") for n in names)
        assert not any(n.startswith("corrected/") for n in names)
        assert not any(n.startswith("overlays/") for n in names)
        assert not any(n.startswith("lut/") for n in names)
        assert not any(n.startswith("measurements/") for n in names)
        assert "manifest.json" in names

    def test_lut_chart_image_included(self, client, auth_cookies, solid_image):
        from calibration.lut_manager import get_lut_manager
        path, _ = solid_image
        mgr = get_lut_manager()
        chart = UPLOADS_DIR / "zzz_datapkg_chart.png"
        Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(chart)
        lut_id = mgr.save_lut(
            _make_lut(), colorchecker_type="test_24", user_name="chartpkg",
            calibration_image_path=str(chart),
        )
        try:
            resp = client.post(
                "/api/v1/reports/data-package",
                json=_payload(path, 120, 80, lut_id),
                cookies=auth_cookies,
            )
            assert resp.status_code == 200, resp.text
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
            names = set(zf.namelist())
            assert f"lut/{lut_id}_chart.png" in names
            manifest = json.loads(zf.read("manifest.json"))
            assert any(l.get("chart_image") for l in manifest["luts"])
        finally:
            mgr.delete_lut(lut_id)
            chart.unlink(missing_ok=True)

    def test_requires_evaluations(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/reports/data-package",
            json={"templateId": "default", "sessionId": "s", "evaluations": []},
            cookies=auth_cookies,
        )
        assert resp.status_code == 400

    def test_missing_image_rejected(self, client, auth_cookies, solid_image, temp_lut):
        path, _ = solid_image
        # Point at a non-existent upload: verification must fail (400).
        payload = _payload(UPLOADS_DIR / "zzz_no_such_image.png", 120, 80, temp_lut)
        resp = client.post(
            "/api/v1/reports/data-package",
            json=payload,
            cookies=auth_cookies,
        )
        assert resp.status_code == 400
