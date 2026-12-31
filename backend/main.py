"""
Image Analyzer Backend - Main Application Entry Point
Run this file from the project root: python backend/main.py
"""

import logging
import os
import sys
from pathlib import Path

# Add backend directory to Python path for imports
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

# Configure structured logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

import asyncio
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from contextlib import asynccontextmanager

from api.routes import setup_routes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    from acquire.source_manager import SourceManager
    from acquire.file_source import FileSource

    source_manager = SourceManager()

    # Register file source
    file_source = FileSource()
    await file_source.initialize()
    source_manager.register_source(file_source)

    app.state.source_manager = source_manager

    # Register AI segmentation models (NanoSAM, etc.)
    from analysis.detection.model_factory import register_default_models
    register_default_models()

    yield

    # Shutdown
    await source_manager.close()


# Create FastAPI application
app = FastAPI(
    title="Image Analyzer API",
    description="Modular image analysis backend service",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware — allowed origins from env var (comma-separated), defaults to localhost dev
_allowed_origins = [
    o.strip()
    for o in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


# ── Authentication Middleware ─────────────────────────────────────

# Paths that don't require authentication
_PUBLIC_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc"}
_PUBLIC_PREFIXES = ("/api/v1/auth/", "/login")


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Redirect unauthenticated users to the login page."""
    path = request.url.path

    # Allow public paths through
    if path in _PUBLIC_PATHS or any(path.startswith(p) for p in _PUBLIC_PREFIXES):
        return await call_next(request)

    # Always allow CORS preflight — must pass before auth check so browser gets
    # the Access-Control headers back.  FastAPI's CORSMiddleware handles the rest.
    if request.method == "OPTIONS":
        return await call_next(request)

    from auth import get_current_user_from_cookies
    user = get_current_user_from_cookies(dict(request.cookies))

    if not user:
        # For API requests (JSON), return 401; for browser navigations, redirect to login
        accept = request.headers.get("accept", "")
        if "text/html" in accept and path != "/login":
            return RedirectResponse(url="/login", status_code=302)
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required"},
        )

    response = await call_next(request)
    return response


# Setup API routes
setup_routes(app)

print("[OK] All API routes configured")
print(f"  - Acquire: /api/v1/acquire")
print(f"  - Analysis: /api/v1/analyze (includes presets)")
print(f"  - Calibration: /api/v1/calibrate")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Image Analyzer API",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/login")
async def login_redirect():
    """Redirect browser to the HTML login page."""
    from api.auth_routes import LOGIN_PAGE_HTML
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=LOGIN_PAGE_HTML)


if __name__ == "__main__":
    import uvicorn

    # Get the directory where main.py is located
    backend_dir = Path(__file__).parent.parent

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        app_dir=str(backend_dir)
    )
