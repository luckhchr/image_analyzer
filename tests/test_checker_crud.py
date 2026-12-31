"""Tests for calibration target CRUD and draft-from-image endpoints."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import cv2  # noqa: E402
from calibration.colorchecker_calibrator import ColorCheckerLoader  # noqa: E402
from test_auto_align import make_chart_image  # noqa: E402


@pytest.fixture
def client():
    from backend.main import app
    c = TestClient(app)
    r = c.post("/api/v1/auth/login", json={"username": "admin", "password": "admin123"})
    assert r.status_code == 200, r.text
    return c


@pytest.fixture
def tmp_checkers_dir(tmp_path, monkeypatch):
    """Point ColorCheckerLoader at a temp dir with an empty index."""
    d = tmp_path / "colorcheckers"
    d.mkdir()
    (d / "index.json").write_text(json.dumps({"colorcheckers": []}), encoding="utf-8")
    monkeypatch.setattr(ColorCheckerLoader, "_colorcheckers_dir", d)
    return d


def _upload_image(client, bgr):
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    resp = client.post(
        "/api/v1/acquire/upload",
        files={"file": ("chart.png", buf.tobytes(), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["path"]


def _grid_labs(rows, cols):
    labs = {}
    for r in range(rows):
        for c in range(cols):
            labs[(r, c)] = (30 + 5 * r, -40 + 10 * c, 20 + 7 * ((r * c) % 5))
    return labs


class TestCheckerCrud:
    def test_save_and_list(self, client, tmp_checkers_dir):
        body = {
            "id": "my_test_target",
            "name": "My Test Target",
            "description": "test",
            "rows": 2,
            "cols": 2,
            "patch_size_mm": 50,
            "sampling_diameter_mm": 10,
            "patches": [
                {"row": 0, "col": 0, "name": "A", "lab": [50, 10, 20]},
                {"row": 0, "col": 1, "name": "B", "lab": [60, -10, 30]},
                {"row": 1, "col": 0, "name": "C", "lab": [40, 5, 15]},
                {"row": 1, "col": 1, "name": "D", "lab": [70, 20, 40]},
            ],
        }
        resp = client.post("/api/v1/calibrate/colorchecker/types", json=body)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["success"] is True
        assert data["checker"]["id"] == "my_test_target"

        lst = client.get("/api/v1/calibrate/colorchecker/types").json()
        entry = next(t for t in lst["types"] if t["id"] == "my_test_target")
        assert entry["builtin"] is False
        assert entry["rows"] == 2 and entry["cols"] == 2

        got = client.get("/api/v1/calibrate/colorchecker/types/my_test_target").json()
        assert got["success"] is True
        assert got["checker"]["rows"] == 2
        assert len(got["checker"]["patches"]) == 4

    def test_save_id_slugified_from_name(self, client, tmp_checkers_dir):
        body = {
            "id": "",
            "name": "My Fancy Chart",
            "rows": 1,
            "cols": 2,
            "patches": [
                {"row": 0, "col": 0, "name": "A", "lab": [50, 0, 0]},
                {"row": 0, "col": 1, "name": "B", "lab": [60, 0, 0]},
            ],
        }
        resp = client.post("/api/v1/calibrate/colorchecker/types", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["checker"]["id"] == "my_fancy_chart"

    def test_save_cannot_overwrite_builtin(self, client, tmp_checkers_dir):
        body = {
            "id": "classic_24",
            "name": "Evil",
            "rows": 2,
            "cols": 2,
            "patches": [
                {"row": 0, "col": 0, "name": "A", "lab": [50, 0, 0]},
                {"row": 0, "col": 1, "name": "B", "lab": [60, 0, 0]},
            ],
        }
        resp = client.post("/api/v1/calibrate/colorchecker/types", json=body)
        assert resp.status_code == 400

    def test_save_requires_patches(self, client, tmp_checkers_dir):
        body = {"name": "Empty", "rows": 2, "cols": 2, "patches": []}
        resp = client.post("/api/v1/calibrate/colorchecker/types", json=body)
        assert resp.status_code == 400

    def test_delete_custom(self, client, tmp_checkers_dir):
        body = {
            "id": "to_delete",
            "name": "To Delete",
            "rows": 1,
            "cols": 1,
            "patches": [{"row": 0, "col": 0, "name": "A", "lab": [50, 0, 0]}],
        }
        assert client.post("/api/v1/calibrate/colorchecker/types", json=body).status_code == 200
        resp = client.delete("/api/v1/calibrate/colorchecker/types/to_delete")
        assert resp.status_code == 200
        assert client.get("/api/v1/calibrate/colorchecker/types/to_delete").status_code == 404

    def test_delete_builtin_forbidden(self, client, tmp_checkers_dir):
        resp = client.delete("/api/v1/calibrate/colorchecker/types/classic_24")
        assert resp.status_code == 400

    def test_delete_missing_404(self, client, tmp_checkers_dir):
        resp = client.delete("/api/v1/calibrate/colorchecker/types/nope")
        assert resp.status_code == 404


class TestDraftFromImage:
    def test_align_and_sample(self, client):
        rows, cols = 4, 6
        labs = _grid_labs(rows, cols)
        chart, _centers = make_chart_image(rows, cols, labs, "swatch")
        path = _upload_image(client, chart)

        align = client.post(
            "/api/v1/calibrate/colorchecker/draft/align",
            json={"image_path": path, "rows": rows, "cols": cols},
        )
        assert align.status_code == 200, align.text
        ad = align.json()
        assert ad["success"] is True
        assert ad["rows"] == rows and ad["cols"] == cols
        assert len(ad["grid_points"]) == rows * cols
        for gp in ad["grid_points"]:
            assert {"row", "col", "x", "y"} <= set(gp)

        sample = client.post(
            "/api/v1/calibrate/colorchecker/draft/sample",
            json={
                "image_path": path,
                "grid_points": ad["grid_points"],
                "sampling_diameter_mm": 10,
                "patch_size_mm": 0,
            },
        )
        assert sample.status_code == 200, sample.text
        sd = sample.json()
        assert sd["success"] is True
        assert len(sd["patches"]) == rows * cols
        for p in sd["patches"]:
            assert len(p["lab"]) == 3
            assert 0 <= p["lab"][0] <= 100
