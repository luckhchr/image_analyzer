"""
Security utilities: path validation and request size enforcement.
"""

import logging
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

# Allowed image extensions (lowercase, with dot)
ALLOWED_EXTENSIONS: frozenset = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff"})

# Magic byte signatures for common image formats
IMAGE_MAGIC_BYTES: List[Tuple[bytes, str]] = [
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"BM", "BMP"),
    (b"II*\x00", "TIFF (little-endian)"),
    (b"MM\x00*", "TIFF (big-endian)"),
]

# Maximum upload size: 50 MB
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def validate_image_magic(file_bytes: bytes) -> str:
    """Validate file content by checking magic bytes against known image signatures.

    Returns the detected format name (e.g., 'JPEG', 'PNG').
    Raises ValueError if no matching signature is found or data is too short.
    """
    if len(file_bytes) < 3:
        raise ValueError("File too small to be a valid image")

    for magic, fmt in IMAGE_MAGIC_BYTES:
        if file_bytes[:len(magic)] == magic:
            return fmt

    raise ValueError(
        f"Uploaded file is not a recognized image format. "
        f"First bytes: {file_bytes[:16].hex()}"
    )


def validate_upload_size(file_bytes: bytes) -> None:
    """Raise ValueError if upload exceeds MAX_UPLOAD_BYTES."""
    size = len(file_bytes)
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File too large: {size / (1024 * 1024):.1f} MB "
            f"(max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"
        )


def sanitize_image_extension(filename: str) -> str:
    """Return a lowercase extension with dot, defaulting to '.jpg' for unknowns."""
    ext = Path(filename).suffix.lower() if filename else ""
    return ext if ext in ALLOWED_EXTENSIONS else ".jpg"


def get_uploads_dir() -> Path:
    """Return the canonical uploads directory.

    Resolves relative to <project_root>/data/uploads — i.e., two levels up from
    this file (backend/common/) then into data/uploads.  This matches the default
    ``FileSource`` upload path so validation and storage agree on the base.
    """
    backend_dir = Path(__file__).resolve().parent.parent  # …/backend
    return backend_dir.parent / "data" / "uploads"        # …/<root>/data/uploads


class AllowedPathValidator:
    """Validates that a given file path resolves within an allowed base directory.

    Prevents path traversal attacks by resolving the absolute path and checking
    that it starts with the configured base directory (e.g., /app/data/uploads/).
    """

    def __init__(self, base_dir: str | Path) -> None:
        self._base = Path(base_dir).resolve()

    def validate(self, user_path: str) -> Path:
        """Resolve and validate a path.  Returns the absolute Path or raises ValueError."""
        try:
            resolved = Path(user_path).resolve()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid path: {user_path}") from exc

        if not resolved.is_absolute():
            raise ValueError("Path resolution failed")

        # Check that the resolved path is inside the allowed base directory
        try:
            resolved.relative_to(self._base)
        except ValueError:
            logger.warning(
                "Path traversal attempt blocked: requested '%s' (resolved '%s'), "
                "allowed base '%s'", user_path, resolved, self._base
            )
            raise ValueError(f"Access denied: path outside allowed directory")

        return resolved


def sanitize_filename_id(user_id: str) -> str:
    """Sanitize a user-supplied ID for safe use as a filename component.

    Rejects any ID containing path separators, '..' segments, null bytes, or other
    characters that could enable path traversal.  Only allows alphanumeric chars,
    hyphens, underscores, and dots (but not leading dots).

    Returns the sanitized ID string.
    Raises ValueError if the ID is unsafe.
    """
    if not user_id:
        raise ValueError("ID must not be empty")

    # Reject null bytes
    if "\x00" in user_id:
        raise ValueError("ID contains invalid characters")

    # Reject path separators (both OS flavors) and backslashes
    if "/" in user_id or "\\" in user_id:
        raise ValueError(f"Access denied: ID contains path separator")

    # Reject '..' segments anywhere
    parts = user_id.split(".")
    if ".." in parts or user_id.startswith(".."):
        raise ValueError("Access denied: ID contains traversal sequence")

    # Only allow safe filename characters: alnum, hyphen, underscore, dot
    import re
    if not re.match(r'^[A-Za-z0-9][A-Za-z0-9._-]*$', user_id):
        raise ValueError(f"Access denied: ID contains invalid characters")

    return user_id
