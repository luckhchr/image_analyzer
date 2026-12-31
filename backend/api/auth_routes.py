"""
Authentication API Routes: login, logout, session status, and HTML login page.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_LONG,
    SESSION_MAX_AGE_SHORT,
    USER_ROLE,
    create_session_token,
    get_current_user_from_cookies,
    hash_password,
    is_admin,
    verify_password,
    _load_users,
    _save_users,
)

router = APIRouter()
logger = logging.getLogger(__name__)


# ── Request / Response Models ─────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str
    remember: bool = False


class LoginResponse(BaseModel):
    success: bool
    message: str
    username: Optional[str] = None


# ── HTML Login Page ───────────────────────────────────────────────

LOGIN_PAGE_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Image Analyzer — Login</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #f3f4f6;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 100vh;
  }
  .login-card {
    background: #fff;
    border-radius: 8px;
    box-shadow: 0 2px 12px rgba(0,0,0,.1);
    padding: 40px 36px 32px;
    width: 100%;
    max-width: 380px;
  }
  .login-card h1 {
    font-size: 22px;
    color: #111827;
    margin-bottom: 4px;
  }
  .login-card p.subtitle {
    font-size: 13px;
    color: #6b7280;
    margin-bottom: 24px;
  }
  label {
    display: block;
    font-size: 13px;
    font-weight: 500;
    color: #374151;
    margin-bottom: 4px;
  }
  input[type="text"],
  input[type="password"] {
    width: 100%;
    padding: 8px 10px;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    font-size: 14px;
    outline: none;
    transition: border-color .15s;
  }
  input:focus { border-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59,130,246,.15); }
  .remember-row {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-top: 12px;
    font-size: 13px;
    color: #374151;
  }
  .remember-row input[type="checkbox"] { width: 16px; height: 16px; accent-color: #3b82f6; }
  button {
    margin-top: 20px;
    width: 100%;
    padding: 9px 0;
    background: #3b82f6;
    color: #fff;
    border: none;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    transition: background .15s;
  }
  button:hover { background: #2563eb; }
  .error-msg {
    margin-top: 12px;
    padding: 8px 10px;
    background: #fef2f2;
    color: #b91c1c;
    border-radius: 6px;
    font-size: 13px;
    display: none;
  }
</style>
</head>
<body>
<div class="login-card">
  <h1>Image Analyzer</h1>
  <p class="subtitle">Sign in to continue</p>
  <form id="loginForm" method="post">
    <label for="username">Username</label>
    <input type="text" id="username" name="username" autocomplete="username" required autofocus>
    <div style="margin-top:14px;">
      <label for="password">Password</label>
      <input type="password" id="password" name="password" autocomplete="current-password" required>
    </div>
    <div class="remember-row">
      <input type="checkbox" id="remember" name="remember">
      <label for="remember" style="margin:0;font-weight:400;">Remember me</label>
    </div>
    <button type="submit">Sign in</button>
    <div class="error-msg" id="errorMsg"></div>
  </form>
</div>
<script>
const form = document.getElementById('loginForm');
const errEl = document.getElementById('errorMsg');

// Show error if passed via URL param
const params = new URLSearchParams(window.location.search);
if (params.get('error')) {
  errEl.textContent = decodeURIComponent(params.get('error'));
  errEl.style.display = 'block';
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errEl.style.display = 'none';
  const username = document.getElementById('username').value.trim();
  const password = document.getElementById('password').value;
  const remember = document.getElementById('remember').checked;
  try {
    const res = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({username, password, remember}),
      credentials: 'include',
    });
    const data = await res.json();
    if (res.ok && data.success) {
      window.location.href = '/';
    } else {
      errEl.textContent = data.message || 'Login failed';
      errEl.style.display = 'block';
    }
  } catch (err) {
    errEl.textContent = 'Network error — check connection';
    errEl.style.display = 'block';
  }
});
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────

@router.get("/login", response_class=HTMLResponse)
async def login_page():
    """Render the HTML login page."""
    return LOGIN_PAGE_HTML


@router.post("/login")
async def login(request: LoginRequest):
    """Authenticate user and set session cookie."""
    users = _load_users()

    if request.username not in users:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    user_record = users[request.username]
    if not verify_password(request.password, user_record["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")

    token = create_session_token(request.username, remember=request.remember)
    max_age = SESSION_MAX_AGE_LONG if request.remember else SESSION_MAX_AGE_SHORT

    resp = JSONResponse({
        "success": True,
        "message": "Logged in successfully",
        "username": request.username,
    })
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@router.post("/logout")
async def logout():
    """Clear session cookie."""
    resp = JSONResponse({"success": True, "message": "Logged out"})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@router.get("/status")
async def auth_status(request: Request):
    """Return current authentication status and username."""
    user = get_current_user_from_cookies(dict(request.cookies))
    return {
        "authenticated": user is not None,
        "username": user,
        "isAdmin": is_admin(user),
    }


@router.post("/users", status_code=201)
async def create_user(request: Request):
    """Create a new user account (admin-only operation).

    Requires an authenticated session.  Stores bcrypt-hashed password.
    """
    current_user = get_current_user_from_cookies(dict(request.cookies))
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    if not is_admin(current_user):
        raise HTTPException(status_code=403, detail="Admin privileges required")

    body = await request.json()
    username = body.get("username", "").strip()
    password = body.get("password", "")
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password are required")

    users = _load_users()
    if username in users:
        raise HTTPException(status_code=409, detail=f"User '{username}' already exists")

    users[username] = {
        "password_hash": hash_password(password),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "role": USER_ROLE,
    }
    _save_users(users)
    logger.info("New user created: %s", username)
    return {"success": True, "message": f"User '{username}' created"}
