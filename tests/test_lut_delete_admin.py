"""Tests for the user role system and admin-only LUT deletion endpoint."""

import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import auth
from auth import hash_password, is_admin
from calibration.lut_manager import get_lut_manager


def _seed_users(users_file: Path, users: dict) -> None:
    users_file.write_text(json.dumps(users), encoding="utf-8")


@pytest.fixture
def users_file(tmp_path, monkeypatch):
    """Point the auth module at a temp users file seeded with an admin and a regular user."""
    f = tmp_path / "users.json"
    _seed_users(f, {
        "admin": {
            "password_hash": hash_password("admin123"),
            "created_at": "2026-01-01T00:00:00+00:00",
            "role": "admin",
        },
        "viewer": {
            "password_hash": hash_password("viewer123"),
            "created_at": "2026-01-01T00:00:00+00:00",
            "role": "user",
        },
    })
    monkeypatch.setattr(auth, "_USERS_FILE", f)
    return f


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from backend.main import app
    return TestClient(app)


def _login(client, username, password):
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    assert resp.status_code == 200, f"login failed for {username}: {resp.text}"
    return client.cookies


# ──────────────────────────────────────────────────────────────
# Role helpers
# ──────────────────────────────────────────────────────────────

class TestRoleHelpers:
    def test_admin_is_admin(self, users_file):
        assert is_admin("admin") is True

    def test_regular_user_is_not_admin(self, users_file):
        assert is_admin("viewer") is False

    def test_unknown_or_empty_is_not_admin(self, users_file):
        assert is_admin("ghost") is False
        assert is_admin(None) is False
        assert is_admin("") is False

    def test_backward_compat_default_admin_without_role(self, tmp_path, monkeypatch):
        # A users file created before the role field existed: admin has no role.
        f = tmp_path / "users.json"
        _seed_users(f, {
            "admin": {
                "password_hash": hash_password("admin123"),
                "created_at": "2026-01-01T00:00:00+00:00",
            },
        })
        monkeypatch.setattr(auth, "_USERS_FILE", f)
        assert is_admin("admin") is True


# ──────────────────────────────────────────────────────────────
# /auth/status exposes isAdmin
# ──────────────────────────────────────────────────────────────

class TestAuthStatus:
    def test_status_reports_is_admin_true_for_admin(self, client, users_file):
        cookies = _login(client, "admin", "admin123")
        data = client.get("/api/v1/auth/status", cookies=cookies).json()
        assert data["authenticated"] is True
        assert data["username"] == "admin"
        assert data["isAdmin"] is True

    def test_status_reports_is_admin_false_for_regular_user(self, client, users_file):
        cookies = _login(client, "viewer", "viewer123")
        data = client.get("/api/v1/auth/status", cookies=cookies).json()
        assert data["username"] == "viewer"
        assert data["isAdmin"] is False


# ──────────────────────────────────────────────────────────────
# LUT delete endpoint authorization
# ──────────────────────────────────────────────────────────────

class TestLutDeleteEndpoint:
    def test_delete_requires_authentication(self, client, users_file):
        resp = client.delete("/api/v1/calibrate/luts/some_lut")
        assert resp.status_code == 401

    def test_delete_forbidden_for_non_admin(self, client, users_file):
        cookies = _login(client, "viewer", "viewer123")
        resp = client.delete("/api/v1/calibrate/luts/some_lut", cookies=cookies)
        assert resp.status_code == 403

    def test_delete_ok_for_admin(self, client, users_file):
        cookies = _login(client, "admin", "admin123")
        mgr = get_lut_manager()
        lut_id = mgr.save_lut(
            {"resolution": 16, "shape": [16, 16, 16], "values": []},
            "classic_24",
            user_name="admin_delete_test",
        )
        assert lut_id, "save_lut should return a LUT id"
        try:
            resp = client.delete(f"/api/v1/calibrate/luts/{lut_id}", cookies=cookies)
            assert resp.status_code == 200, resp.text
            assert resp.json()["success"] is True
            assert mgr.load_lut(lut_id) is None, "LUT should be deleted"
        finally:
            mgr.delete_lut(lut_id)

    def test_delete_admin_missing_lut_returns_404(self, client, users_file):
        cookies = _login(client, "admin", "admin123")
        resp = client.delete("/api/v1/calibrate/luts/does_not_exist", cookies=cookies)
        assert resp.status_code == 404
