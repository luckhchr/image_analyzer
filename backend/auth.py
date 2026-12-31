"""
Simple authentication module.
Cookie-based sessions with bcrypt password hashing.
"""

import hashlib
import hmac
import json
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────

SESSION_COOKIE_NAME = "ia_session"
SESSION_MAX_AGE_SHORT = 3600          # 1 hour for non-persistent sessions
SESSION_MAX_AGE_LONG = 86400 * 30     # 30 days for "remember me"
SECRET_KEY = os.getenv("AUTH_SECRET_KEY", secrets.token_hex(32))

# JSON file that stores user records: { username: { password_hash, created_at } }
_USERS_FILE = Path(__file__).parent.parent / "config" / "users.json"


# ── Default credentials ───────────────────────────────────────────

DEFAULT_USERNAME = "admin"
DEFAULT_PASSWORD = "admin123"  # Will be hashed on first load; change in production!

# User roles
ADMIN_ROLE = "admin"
USER_ROLE = "user"


def _ensure_users_file() -> None:
    """Create the users file with a default admin user if it doesn't exist."""
    _USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not _USERS_FILE.exists():
        import bcrypt
        pw_hash = bcrypt.hashpw(DEFAULT_PASSWORD.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        data = {
            DEFAULT_USERNAME: {
                "password_hash": pw_hash,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "role": ADMIN_ROLE,
            }
        }
        _USERS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_users() -> dict:
    """Load user records from disk."""
    _ensure_users_file()
    try:
        return json.loads(_USERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError):
        _ensure_users_file()
        return json.loads(_USERS_FILE.read_text(encoding="utf-8"))


def _save_users(users: dict) -> None:
    """Persist user records to disk."""
    _USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


# ── Password helpers ──────────────────────────────────────────────

def hash_password(plain: str) -> str:
    import bcrypt
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    import bcrypt
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


# ── Role helpers ──────────────────────────────────────────────────

def get_user_role(username: Optional[str]) -> str:
    """Return the role for a user (``ADMIN_ROLE`` or ``USER_ROLE``).

    Backward compatible: records created before the ``role`` field existed
    are treated as admin only if they are the default admin account.
    """
    if not username:
        return USER_ROLE
    record = _load_users().get(username)
    if not record:
        return USER_ROLE
    role = record.get("role")
    if role:
        return role
    return ADMIN_ROLE if username == DEFAULT_USERNAME else USER_ROLE


def is_admin(username: Optional[str]) -> bool:
    """Return True if the given user has the admin role."""
    return get_user_role(username) == ADMIN_ROLE


# ── Session token helpers ─────────────────────────────────────────

def _sign_token(payload: dict) -> str:
    """Create an HMAC-signed session token (base64)."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"{sig}.{body.decode('utf-8')}"


def _verify_token(token: str) -> Optional[dict]:
    """Verify and decode a session token. Returns payload dict or None."""
    try:
        sig, body = token.split(".", 1)
        expected = hmac.new(
            SECRET_KEY.encode("utf-8"), body.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(body)
        # Check expiry
        exp = payload.get("exp")
        if exp and datetime.fromtimestamp(exp, tz=timezone.utc) < datetime.now(timezone.utc):
            return None
        return payload
    except Exception:
        return None


def create_session_token(username: str, remember: bool = False) -> str:
    """Create a signed session token for the given user."""
    max_age = SESSION_MAX_AGE_LONG if remember else SESSION_MAX_AGE_SHORT
    exp_ts = (datetime.now(timezone.utc) + timedelta(seconds=max_age)).timestamp()
    payload = {
        "user": username,
        "exp": exp_ts,
        "iat": datetime.now(timezone.utc).timestamp(),
    }
    return _sign_token(payload)


def get_current_user_from_cookies(cookies_dict: dict) -> Optional[str]:
    """Extract the current username from a FastAPI request.cookies dict."""
    token = cookies_dict.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    payload = _verify_token(token)
    if payload:
        return payload.get("user")
    return None


def get_current_user_from_cookie(cookie_header: Optional[str]) -> Optional[str]:
    """Extract the current username from a raw Cookie header string."""
    if not cookie_header:
        return None

    for part in cookie_header.split(";"):
        part = part.strip()
        if part.startswith(f"{SESSION_COOKIE_NAME}="):
            token = part[len(SESSION_COOKIE_NAME) + 1:].strip()
            payload = _verify_token(token)
            if payload:
                return payload.get("user")
    return None


def get_current_user(request_cookie: Optional[str]) -> str:
    """FastAPI dependency that returns the current authenticated username.

    Raises HTTPException(401) if not authenticated.  Use as a route dependency:
        async def my_route(user: str = Depends(get_current_user)): ...
    """
    from fastapi import HTTPException
    user = get_current_user_from_cookie(request_cookie)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user
