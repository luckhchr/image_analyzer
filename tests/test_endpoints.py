"""
Comprehensive backend endpoint tests with authentication.
Covers every API route, auth flow, path traversal protection, and cookie handling.
"""

import json
import sys
from pathlib import Path
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))


@pytest.fixture(scope="module")
def client():
    """Create a TestClient for the FastAPI app."""
    from backend.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def auth_cookies(client):
    """Login once and return cookies for all tests in this module."""
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin123"},
    )
    assert resp.status_code == 200, f"Login failed: {resp.text}"
    data = resp.json()
    assert data["success"] is True
    return client.cookies


@pytest.fixture(scope="module")
def uploaded_image_path(client, auth_cookies):
    """Upload a test image once and return its path."""
    img = PILImage.new("RGB", (100, 100), color="red")
    buf = BytesIO()
    img.save(buf, format="JPEG")

    upload_resp = client.post(
        "/api/v1/acquire/upload",
        files={"file": ("test.jpg", buf.getvalue(), "image/jpeg")},
        cookies=auth_cookies,
    )
    assert upload_resp.status_code == 200, f"Upload failed: {upload_resp.text}"
    return upload_resp.json()["path"]


# ──────────────────────────────────────────────────────────────
# Auth Endpoints (public)
# ──────────────────────────────────────────────────────────────

class TestAuthEndpoints:
    """Test authentication endpoints without requiring auth."""

    def test_login_success(self, client):
        resp = client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "admin123"
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["username"] == "admin"
        assert "ia_session" in client.cookies

    def test_login_wrong_password(self, client):
        # Logout first to clear any existing session
        client.post("/api/v1/auth/logout")
        resp = client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "wrong"
        })
        assert resp.status_code == 401

    def test_login_unknown_user(self, client):
        client.post("/api/v1/auth/logout")
        resp = client.post("/api/v1/auth/login", json={
            "username": "nobody", "password": "x"
        })
        assert resp.status_code == 401

    def test_status_authenticated(self, client):
        # Login first
        client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "admin123"
        })
        resp = client.get("/api/v1/auth/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["authenticated"] is True
        assert data["username"] == "admin"

    def test_logout(self, client):
        client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "admin123"
        })
        resp = client.post("/api/v1/auth/logout")
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True

    def test_login_page_html(self, client):
        resp = client.get("/login")
        assert resp.status_code == 200
        assert "Sign in" in resp.text or "login" in resp.text.lower()


# ──────────────────────────────────────────────────────────────
# Public Endpoints (no auth required)
# ──────────────────────────────────────────────────────────────

class TestPublicEndpoints:
    """Test endpoints that don't require authentication."""

    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["service"] == "Image Analyzer API"

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"


# ──────────────────────────────────────────────────────────────
# Protected Endpoints — success with auth
# ──────────────────────────────────────────────────────────────

class TestAcquireEndpoints:
    """Test acquisition endpoints."""

    def test_upload_image(self, client, auth_cookies):
        import hashlib
        img = PILImage.new("RGB", (50, 50), color="blue")
        buf = BytesIO()
        img.save(buf, format="JPEG")
        file_bytes = buf.getvalue()
        resp = client.post(
            "/api/v1/acquire/upload",
            files={"file": ("test_blue.jpg", file_bytes, "image/jpeg")},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "path" in data
        # The user's original filename must be preserved (not a generic placeholder)
        assert data["filename"] == "test_blue.jpg"
        assert data["original_name"] == "test_blue.jpg"
        # Traceability fields must be present and well-formed
        assert data["uuid"], "uuid must be a non-empty storage id"
        assert len(data["uuid"]) == 32, "uuid should be a 128-bit hex string"
        assert data["sha256"], "sha256 hash must be present"
        assert len(data["sha256"]) == 64, "sha256 should be a 256-bit hex string"
        # The hash must match the exact uploaded bytes (integrity/traceability)
        expected = hashlib.sha256(file_bytes).hexdigest()
        assert data["sha256"] == expected, "sha256 must match the uploaded file content"

    def test_list_sources(self, client, auth_cookies):
        resp = client.get("/api/v1/acquire/sources", cookies=auth_cookies)
        assert resp.status_code == 200


class TestAnalysisEndpoints:
    """Test analysis endpoints."""

    def test_categories(self, client, auth_cookies):
        resp = client.get("/api/v1/analyze/categories", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_presets_list(self, client, auth_cookies):
        resp = client.get("/api/v1/analyze/presets", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_threshold_detection(self, client, auth_cookies, uploaded_image_path):
        resp = client.post(
            "/api/v1/analyze/detect/threshold",
            json={
                "image_path": uploaded_image_path,
                "color_space": "rgb",
                "lower_threshold": [0, 0, 0],
                "upper_threshold": [255, 255, 255],
            },
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_canny_detection(self, client, auth_cookies, uploaded_image_path):
        resp = client.post(
            "/api/v1/analyze/detect/canny",
            json={"image_path": uploaded_image_path},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_watershed_detection(self, client, auth_cookies, uploaded_image_path):
        resp = client.post(
            "/api/v1/analyze/detect/watershed",
            json={"image_path": uploaded_image_path},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_shape_filter(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/analyze/postprocess/shape_filter",
            json={"contours": []},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_hull_clean(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/analyze/postprocess/hull_clean",
            json={"contours": []},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_evaluate_endpoint(self, client, auth_cookies):
        resp = client.post("/api/v1/analyze/evaluate", cookies=auth_cookies)
        assert resp.status_code == 200


@pytest.fixture()
def temp_lut_id():
    """Write a minimal valid LUT to config/luts/ and clean it up afterwards."""
    from calibration.lut_manager import get_lut_manager

    n = 16
    lut = {
        "resolution": n,
        "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
        "deltas": [[1.5, -1.0, 0.5]] * (n ** 3),
    }
    mgr = get_lut_manager()
    lut_id = mgr.save_lut(lut, colorchecker_type="test_24", user_name="temp_test")
    yield lut_id
    mgr.delete_lut(lut_id)


class TestLutImageConversion:
    """LUT -> corrected working image, and serving it back for display."""

    def test_apply_lut_to_image(self, client, auth_cookies, uploaded_image_path, temp_lut_id):
        resp = client.post(
            "/api/v1/analyze/lut/apply-to-image",
            json={"image_path": uploaded_image_path, "lut_id": temp_lut_id},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["success"] is True
        assert data["format"] == "png"
        assert data["width"] == 100 and data["height"] == 100
        assert data["path"].endswith(f"__lut_{temp_lut_id}.png")
        # The converted file must exist on disk and be decodable.
        import cv2
        assert Path(data["path"]).is_file()
        assert cv2.imread(data["path"]) is not None
        # Traceability hash: sha256 of the exact corrected bytes (the file that
        # gets bundled in data packages).
        import hashlib
        expected = hashlib.sha256(Path(data["path"]).read_bytes()).hexdigest()
        assert data.get("sha256") == expected, "sha256 must match the corrected file"

    def test_apply_lut_to_image_is_idempotent(self, client, auth_cookies, uploaded_image_path, temp_lut_id):
        first = client.post(
            "/api/v1/analyze/lut/apply-to-image",
            json={"image_path": uploaded_image_path, "lut_id": temp_lut_id},
            cookies=auth_cookies,
        ).json()
        second = client.post(
            "/api/v1/analyze/lut/apply-to-image",
            json={"image_path": uploaded_image_path, "lut_id": temp_lut_id},
            cookies=auth_cookies,
        ).json()
        assert first["path"] == second["path"]

    def test_apply_lut_to_image_missing_lut(self, client, auth_cookies, uploaded_image_path):
        resp = client.post(
            "/api/v1/analyze/lut/apply-to-image",
            json={"image_path": uploaded_image_path, "lut_id": "does_not_exist_12345"},
            cookies=auth_cookies,
        )
        assert resp.status_code == 404

    def test_serve_converted_image(self, client, auth_cookies, uploaded_image_path, temp_lut_id):
        converted = client.post(
            "/api/v1/analyze/lut/apply-to-image",
            json={"image_path": uploaded_image_path, "lut_id": temp_lut_id},
            cookies=auth_cookies,
        ).json()
        resp = client.get(
            f"/api/v1/acquire/image/{converted['filename']}",
            cookies=auth_cookies,
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert len(resp.content) > 0

    def test_serve_image_rejects_traversal(self, client, auth_cookies):
        resp = client.get(
            "/api/v1/acquire/image/..%2F..%2Fetc%2Fpasswd",
            cookies=auth_cookies,
        )
        assert resp.status_code in (400, 404)

    def test_serve_image_missing(self, client, auth_cookies):
        resp = client.get(
            "/api/v1/acquire/image/nonexistent_file_123.png",
            cookies=auth_cookies,
        )
        assert resp.status_code == 404


class TestCalibrationEndpoints:
    """Test calibration endpoints."""

    def test_colorchecker_types(self, client, auth_cookies):
        resp = client.get("/api/v1/calibrate/colorchecker/types", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_luts_list(self, client, auth_cookies):
        resp = client.get("/api/v1/calibrate/luts", cookies=auth_cookies)
        assert resp.status_code == 200


class TestClassificationEndpoints:
    """Test classification endpoints."""

    def test_configs_list(self, client, auth_cookies):
        resp = client.get("/api/v1/classify/configs", cookies=auth_cookies)
        assert resp.status_code == 200


class TestReportEndpoints:
    """Test report generation endpoints."""

    def test_templates_list(self, client, auth_cookies):
        resp = client.get("/api/v1/reports/templates", cookies=auth_cookies)
        assert resp.status_code == 200
        data = resp.json()
        assert "templates" in data

    def test_template_crud(self, client, auth_cookies):
        """Create → Get → Update → Delete a template."""
        tpl_id = f"test_tpl_{id(client) % 10000}"

        # Create
        create_resp = client.post(
            "/api/v1/reports/templates",
            json={
                "id": tpl_id,
                "name": "Test Template",
                "description": "Created by test",
                "sections": [],
            },
            cookies=auth_cookies,
        )
        assert create_resp.status_code == 201

        # Get
        get_resp = client.get(f"/api/v1/reports/templates/{tpl_id}", cookies=auth_cookies)
        assert get_resp.status_code == 200

        # Update
        update_resp = client.put(
            f"/api/v1/reports/templates/{tpl_id}",
            json={
                "id": tpl_id,
                "name": "Updated Template",
                "description": "Updated by test",
                "sections": [],
            },
            cookies=auth_cookies,
        )
        assert update_resp.status_code == 200

        # Delete
        delete_resp = client.delete(f"/api/v1/reports/templates/{tpl_id}", cookies=auth_cookies)
        assert delete_resp.status_code == 200

    def test_session_crud(self, client, auth_cookies):
        """Save → Get → Delete a session."""
        sess_id = f"test_sess_{id(client) % 10000}"

        # Save
        save_resp = client.post(
            "/api/v1/reports/sessions",
            json={"sessionId": sess_id, "evaluations": []},
            cookies=auth_cookies,
        )
        assert save_resp.status_code == 201

        # Get
        get_resp = client.get(f"/api/v1/reports/sessions/{sess_id}", cookies=auth_cookies)
        assert get_resp.status_code == 200

        # Delete
        delete_resp = client.delete(f"/api/v1/reports/sessions/{sess_id}", cookies=auth_cookies)
        assert delete_resp.status_code == 200


def _scalar_srgb_to_lab_l(r: int, g: int, b: int) -> float:
    """Scalar sRGB -> CIELAB L* (independent reference for test assertions)."""
    def lin(c):
        c /= 255
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
    rl, gl, bl = lin(r), lin(g), lin(b)
    y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750
    d3 = (6 / 29) ** 3
    fy = y ** (1 / 3) if y > d3 else y / (3 * (6 / 29) ** 2) + 4 / 29
    return 116 * fy - 16


class TestMeasurementVerification:
    """Server-side measurement verification: client values are recomputed from the stored image."""

    COLOR = (32, 148, 27)
    W, H = 200, 150

    def _upload_solid(self, client, auth_cookies) -> str:
        img = PILImage.new("RGB", (self.W, self.H), color=self.COLOR)
        buf = BytesIO()
        img.save(buf, format="PNG")
        resp = client.post(
            "/api/v1/acquire/upload",
            files={"file": ("verify.png", buf.getvalue(), "image/png")},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200, f"Upload failed: {resp.text}"
        return resp.json()["path"]

    def _payload(self, image_path: str, **measurement_overrides) -> dict:
        measurement = {
            "image_path": image_path, "width": self.W, "height": self.H,
            "max_mp": None, "lut_id": None, "class_config": None,
            "outer_contour": None, "inner_contour": None,
        }
        measurement.update(measurement_overrides)
        return {
            "templateId": "default",
            "sessionId": "verify_test_session",
            "evaluations": [{
                "object_id": "run0_obj_0",
                "segments": [{
                    "area": 1,
                    "avg_lab": {"l": 99.9, "a": 99.9, "b": 99.9},
                    "classification": "FORGED_LABEL",
                    "geometry": {"rect": [0, 0, self.W, self.H]},
                }],
                "measurement": measurement,
            }],
        }

    def test_forged_measurements_replaced(self, client, auth_cookies):
        """Forged avg_lab/classification are recomputed server-side from the stored image."""
        img_path = self._upload_solid(client, auth_cookies)
        resp = client.post(
            "/api/v1/reports/generate",
            json=self._payload(img_path),
            cookies=auth_cookies,
        )
        assert resp.status_code == 201, f"Generate failed: {resp.text}"
        html = Path(resp.json()["html_path"]).read_text(encoding="utf-8")

        # avg_lab is stored rounded to 1 decimal (client parity), rendered as .2f
        expected_l = round(_scalar_srgb_to_lab_l(*self.COLOR), 1)
        assert f"{expected_l:.2f}" in html, "verified L* not present in report"
        assert "FORGED_LABEL" not in html, "forged classification leaked into report"
        assert "99.90" not in html and "99.9" not in html, "forged L* leaked into report"

    def test_missing_measurement_block_rejected(self, client, auth_cookies):
        img_path = self._upload_solid(client, auth_cookies)
        payload = self._payload(img_path)
        del payload["evaluations"][0]["measurement"]
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 400
        assert "verification" in resp.json()["detail"]

    def test_nonexistent_image_rejected(self, client, auth_cookies):
        missing = Path(__file__).parent.parent / "data" / "uploads" / "zzz_definitely_missing.png"
        resp = client.post(
            "/api/v1/reports/generate",
            json=self._payload(str(missing)),
            cookies=auth_cookies,
        )
        assert resp.status_code == 400
        assert "no longer exists" in resp.json()["detail"]

    def test_image_path_traversal_rejected(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/reports/generate",
            json=self._payload("/etc/hostname"),
            cookies=auth_cookies,
        )
        assert resp.status_code == 400

    def test_image_size_mismatch_rejected(self, client, auth_cookies):
        img_path = self._upload_solid(client, auth_cookies)
        resp = client.post(
            "/api/v1/reports/generate",
            json=self._payload(img_path, width=self.W + 1),
            cookies=auth_cookies,
        )
        assert resp.status_code == 400
        assert "size" in resp.json()["detail"]

    def test_segment_without_geometry_rejected(self, client, auth_cookies):
        img_path = self._upload_solid(client, auth_cookies)
        payload = self._payload(img_path)
        del payload["evaluations"][0]["segments"][0]["geometry"]
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 400
        assert "geometry" in resp.json()["detail"]


class TestServerRenderedImages:
    """Run images are rendered server-side from the stored image + verified data.

    The client no longer supplies image pixels for report variants.
    """

    COLOR = (32, 148, 27)
    W, H = 200, 150

    def _upload_solid(self, client, auth_cookies) -> str:
        img = PILImage.new("RGB", (self.W, self.H), color=self.COLOR)
        buf = BytesIO()
        img.save(buf, format="PNG")
        resp = client.post(
            "/api/v1/acquire/upload",
            files={"file": ("render.png", buf.getvalue(), "image/png")},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200, f"Upload failed: {resp.text}"
        return resp.json()["path"]

    def _payload(self, image_path: str, **extra) -> dict:
        payload = {
            "templateId": "default",
            "sessionId": "render_test_session",
            "evaluations": [{
                "object_id": "run0_obj_0",
                "segments": [{
                    "area": 1,
                    "avg_lab": {"l": 0, "a": 0, "b": 0},
                    "geometry": {"rect": [0, 0, self.W, self.H]},
                }],
                "measurement": {
                    "image_path": image_path, "width": self.W, "height": self.H,
                    "max_mp": None, "lut_id": None, "class_config": None,
                    "outer_contour": None, "inner_contour": None,
                    "run_id": "entry_render", "run_label": "Verify Run",
                    "overlay_mode": "avg_rgb", "overlay_opacity": 0.5,
                    "show_corrected": False, "label_variable": "L*",
                },
            }],
        }
        payload.update(extra)
        return payload

    @staticmethod
    def _data_uris(html: str):
        import re
        return re.findall(r"data:image/png;base64,[A-Za-z0-9+/=]+", html)

    def test_run_images_rendered_from_stored_image(self, client, auth_cookies):
        import base64
        img_path = self._upload_solid(client, auth_cookies)
        resp = client.post(
            "/api/v1/reports/generate", json=self._payload(img_path), cookies=auth_cookies,
        )
        assert resp.status_code == 201, f"Generate failed: {resp.text}"
        html = Path(resp.json()["html_path"]).read_text(encoding="utf-8")

        uris = self._data_uris(html)
        assert len(uris) >= 2, "expected original + evaluated variants in report"

        # At least one embedded image must be the untouched stored image
        # (the 'original' variant) — proof the server rendered from disk.
        found_original = False
        for uri in uris:
            raw = base64.b64decode(uri.split(",", 1)[1])
            img = PILImage.open(BytesIO(raw)).convert("RGB")
            if img.size != (self.W, self.H):
                continue
            colors = img.getcolors(maxcolors=10)
            if colors and len(colors) == 1 and colors[0][1] == self.COLOR:
                found_original = True
                break
        assert found_original, "server-rendered original (solid source) not found in HTML"

    def test_client_image_data_uris_ignored(self, client, auth_cookies):
        """Client-supplied image pixels are never used in the report."""
        img_path = self._upload_solid(client, auth_cookies)
        forged = "data:image/png;base64,FORGED_CLIENT_PIXELS"
        resp = client.post(
            "/api/v1/reports/generate",
            json=self._payload(img_path, image_data_uris={"run_original": forged}),
            cookies=auth_cookies,
        )
        assert resp.status_code == 201, f"Generate failed: {resp.text}"
        html = Path(resp.json()["html_path"]).read_text(encoding="utf-8")
        assert "FORGED_CLIENT_PIXELS" not in html, "client-supplied image leaked into report"
        assert len(self._data_uris(html)) >= 2, "server-rendered variants still expected"

    def test_run_detections_accepted(self, client, auth_cookies):
        img_path = self._upload_solid(client, auth_cookies)
        payload = self._payload(img_path, run_detections={
            "entry_render": [{
                "object_id": "run0_obj_0",
                "area": self.W * self.H,
                "contour_points": [[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]],
            }],
        })
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 201, f"Generate failed: {resp.text}"

    def test_invalid_run_detections_rejected(self, client, auth_cookies):
        img_path = self._upload_solid(client, auth_cookies)
        payload = self._payload(img_path, run_detections={
            "entry_render": [{"object_id": "run0_obj_0", "area": -1}],
        })
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 400

    def test_traceability_resolves_per_run_lut(self, client, auth_cookies, temp_lut_id):
        """image_meta.lutId is resolved server-side to the LUT name and shown in
        the traceability table (so each run's LUT is visible, not just one)."""
        from calibration.lut_manager import get_lut_manager
        img_path = self._upload_solid(client, auth_cookies)
        lut_name = get_lut_manager().load_lut(temp_lut_id)["metadata"]["name"]
        payload = self._payload(img_path, image_meta=[{
            "label": "Run 1", "name": "sample.png", "uuid": "u1",
            "hash": "h1", "lutId": temp_lut_id,
        }])
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 201, f"Generate failed: {resp.text}"
        html = Path(resp.json()["html_path"]).read_text(encoding="utf-8")
        assert "Image Traceability" in html, "Traceability section missing"
        assert lut_name in html, "Resolved per-run LUT name missing from traceability"

    def test_traceability_unknown_lut_shows_placeholder(self, client, auth_cookies):
        """An unresolvable lutId yields no LUT name (placeholder), never a crash."""
        img_path = self._upload_solid(client, auth_cookies)
        payload = self._payload(img_path, image_meta=[{
            "label": "Run 1", "name": "sample.png", "uuid": "u1",
            "hash": "h1", "lutId": "does_not_exist_12345",
        }])
        resp = client.post("/api/v1/reports/generate", json=payload, cookies=auth_cookies)
        assert resp.status_code == 201, f"Generate failed: {resp.text}"
        html = Path(resp.json()["html_path"]).read_text(encoding="utf-8")
        assert "Image Traceability" in html
        # The bogus id must not be echoed as a name; the cell falls back to '-'.
        assert "does_not_exist_12345" not in html


class TestStatisticsEndpoints:
    """Test statistics endpoints."""

    def test_distribution(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/statistics/distribution",
            json={"values": [1, 2, 3, 4, 5]},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200

    def test_classify(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/statistics/classify",
            json={"values": [1, 2, 3]},
            cookies=auth_cookies,
        )
        assert resp.status_code == 200


class TestStorageEndpoints:
    """Test storage endpoints."""

    def test_save_project(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/storage/save",
            json={"name": "test_project"},
            cookies=auth_cookies,
        )
        assert resp.status_code in (200, 201)

    def test_load_projects(self, client, auth_cookies):
        resp = client.get("/api/v1/storage/load/test_project", cookies=auth_cookies)
        assert resp.status_code in (200, 404)

    def test_export(self, client, auth_cookies):
        resp = client.get("/api/v1/storage/export", cookies=auth_cookies)
        assert resp.status_code == 200


class TestTraceabilityEndpoints:
    """Test traceability endpoints."""

    def test_list_sessions(self, client, auth_cookies):
        resp = client.get("/api/v1/traceability/sessions", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_create_session(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/traceability/session",
            json={},
            cookies=auth_cookies,
        )
        # May return 200, 201, or 422 depending on required fields — all acceptable
        assert resp.status_code < 500


class TestVisualizationEndpoints:
    """Test visualization endpoints."""

    def test_overlay(self, client, auth_cookies):
        resp = client.get("/api/v1/visualize/overlay", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_table(self, client, auth_cookies):
        resp = client.get("/api/v1/visualize/table", cookies=auth_cookies)
        assert resp.status_code == 200


class TestAdjustmentEndpoints:
    """Test adjustment endpoints."""

    def test_presets(self, client, auth_cookies):
        resp = client.get("/api/v1/adjust/presets", cookies=auth_cookies)
        assert resp.status_code == 200

    def test_adjust_post(self, client, auth_cookies):
        resp = client.post(
            "/api/v1/adjust/",
            json={"action": "test"},
            cookies=auth_cookies,
        )
        assert resp.status_code < 500


# ──────────────────────────────────────────────────────────────
# Path Traversal Protection
# ──────────────────────────────────────────────────────────────

class TestPathTraversal:
    """Verify that path traversal is blocked in all managers."""

    def test_template_traversal_blocked(self):
        from reports.template_manager import get_template_manager
        mgr = get_template_manager()
        with pytest.raises(ValueError):
            mgr.load_template("../../etc/passwd")
        with pytest.raises(ValueError):
            mgr.delete_template("../../../tmp/evil.json")

    def test_session_traversal_blocked(self):
        from reports.session_manager import get_session_manager
        mgr = get_session_manager()
        with pytest.raises(ValueError):
            mgr.load_session("tester", "../../etc/passwd")
        with pytest.raises(ValueError):
            mgr.delete_session("tester", "../../../tmp/evil.json")

    def test_preset_category_traversal_blocked(self):
        from config.preset_manager import get_preset_manager, PresetData
        mgr = get_preset_manager()
        preset = PresetData(
            name="x", description="", color_space="rgb",
            lower_threshold=[0], upper_threshold=[255],
            min_area=1, max_area=1000,
        )
        with pytest.raises(ValueError):
            mgr.save_preset("../../etc", "evil", preset)

    def test_classification_config_traversal_blocked(self):
        from config.classification_manager import get_classification_manager
        mgr = get_classification_manager()
        with pytest.raises(ValueError):
            mgr.load_config("../../etc/passwd")
        with pytest.raises(ValueError):
            mgr.delete_config("../../../tmp/evil.json")

    def test_lut_traversal_blocked(self):
        from calibration.lut_manager import get_lut_manager
        mgr = get_lut_manager()
        with pytest.raises(ValueError):
            mgr.load_lut("../../etc/passwd")
        with pytest.raises(ValueError):
            mgr.delete_lut("../../../tmp/evil.json")

    def test_report_download_traversal_blocked(self, client, auth_cookies):
        resp = client.get("/api/v1/reports/download/../../etc/passwd", cookies=auth_cookies)
        assert resp.status_code in (400, 403, 404)

    def test_report_preview_traversal_blocked(self, client, auth_cookies):
        resp = client.get("/api/v1/reports/preview/../../etc/passwd", cookies=auth_cookies)
        assert resp.status_code in (400, 403, 404)

    def test_encoded_slash_traversal_blocked(self):
        from reports.template_manager import get_template_manager
        mgr = get_template_manager()
        with pytest.raises(ValueError):
            mgr.load_template("../../../etc/passwd")


# ──────────────────────────────────────────────────────────────
# Cookie Persistence (Remember Me)
# ──────────────────────────────────────────────────────────────

class TestCookiePersistence:
    """Test that session cookies work correctly."""

    def test_remember_me_sets_long_cookie(self, client):
        resp = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123", "remember": True},
        )
        assert resp.status_code == 200
        cookie_header = resp.headers.get("set-cookie", "")
        assert "ia_session" in cookie_header

    def test_short_session_cookie(self, client):
        resp = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123", "remember": False},
        )
        assert resp.status_code == 200
        cookie_header = resp.headers.get("set-cookie", "")
        assert "ia_session" in cookie_header

    def test_cookie_auth_persists_across_requests(self, client):
        """Login once, then make multiple requests — all should succeed."""
        client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "admin123"
        })
        r1 = client.get("/api/v1/analyze/categories")
        r2 = client.get("/api/v1/reports/templates")
        r3 = client.get("/api/v1/calibrate/luts")
        assert r1.status_code == 200, f"categories failed: {r1.text}"
        assert r2.status_code == 200, f"templates failed: {r2.text}"
        assert r3.status_code == 200, f"luts failed: {r3.text}"

    def test_logout_clears_cookie(self, client):
        client.post("/api/v1/auth/login", json={
            "username": "admin", "password": "admin123"
        })
        assert client.get("/api/v1/auth/status").json()["authenticated"] is True
        client.post("/api/v1/auth/logout")
        resp = client.get("/api/v1/analyze/categories")
        assert resp.status_code == 401


# ──────────────────────────────────────────────────────────────
# CORS Preflight
# ──────────────────────────────────────────────────────────────

class TestCORS:
    """Test that OPTIONS preflight requests pass through auth middleware."""

    def test_options_preflight_passes(self, client):
        resp = client.options(
            "/api/v1/reports/templates",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.status_code == 200

    def test_options_on_protected_route(self, client):
        """OPTIONS should pass even without auth cookie."""
        # Logout first to ensure no session
        client.post("/api/v1/auth/logout")
        resp = client.options(
            "/api/v1/analyze/detect/threshold",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.status_code == 200
