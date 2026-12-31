"""
Report Session Manager - Persist collected evaluation sessions for reference-based report generation.
Sessions are stored as JSON files to avoid shipping megabytes through the reverse proxy.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import ReportTag
from common.security import sanitize_filename_id

_SAFE_USER_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


class SessionManager:
    """Manages report session JSON files."""

    _instance: Optional["SessionManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.sessions_dir = Path(__file__).parent.parent.parent / "data" / "report_sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True

    def _user_dir(self, user: str) -> Path:
        """Per-user session directory (sessions are private to their owner)."""
        if _SAFE_USER_RE.match(user):
            safe_user = user
        else:
            # Unusual username: stable hash to avoid collisions/special chars
            safe_user = "u_" + hashlib.sha1(user.encode("utf-8")).hexdigest()[:16]
        d = self.sessions_dir / safe_user
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _session_file(self, user: str, session_id: str) -> Path:
        safe_id = sanitize_filename_id(session_id)
        return self._user_dir(user) / f"{safe_id}.json"

    def save_session(
        self,
        user: str,
        session_id: str,
        evaluations: List[Dict[str, Any]],
        tags: Optional[List[Dict[str, str]]] = None,
        testdata: Optional[Dict[str, Any]] = None,
        grouping_keys: Optional[List[str]] = None,
    ) -> bool:
        """Save a collected session to disk (scoped to the owning user)."""
        try:
            data = {
                "sessionId": session_id,
                "owner": user,
                "createdAt": datetime.now(timezone.utc).isoformat(),
                "evaluations": evaluations,
                "tags": tags or [],
                "testdata": testdata or {},
                "groupingKeys": grouping_keys or [],
            }
            file = self._session_file(user, session_id)
            with open(file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving session '{session_id}': {e}")
            return False

    def load_session(self, user: str, session_id: str) -> Optional[Dict[str, Any]]:
        """Load a session by ID. Returns None for missing sessions OR sessions owned by another user."""
        safe_id = sanitize_filename_id(session_id)
        file = self._session_file(user, session_id)
        if not file.exists():
            return None
        try:
            with open(file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading session '{session_id}': {e}")
            return None

    def delete_session(self, user: str, session_id: str) -> bool:
        """Delete a session by ID (only within the owner's directory)."""
        safe_id = sanitize_filename_id(session_id)
        file = self._session_file(user, session_id)
        if not file.exists():
            return False
        try:
            file.unlink()
            return True
        except Exception as e:
            print(f"Error deleting session '{session_id}': {e}")
            return False

    def list_sessions(self, user: str) -> List[str]:
        """List session IDs owned by the given user."""
        return sorted(f.stem for f in self._user_dir(user).glob("*.json"))


def get_session_manager() -> SessionManager:
    return SessionManager()
