"""
Report Template Manager - Load, save, and manage report template files.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import ReportTemplate
from common.security import sanitize_filename_id


class TemplateManager:
    """Manages report template JSON files."""

    _instance: Optional["TemplateManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.templates_dir = Path(__file__).parent.parent.parent / "config" / "report_templates"
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True

    def list_templates(self) -> List[str]:
        """List all template file stems."""
        return sorted(f.stem for f in self.templates_dir.glob("*.json"))

    def load_template(self, template_id: str) -> Optional[ReportTemplate]:
        """Load a report template by ID."""
        safe_id = sanitize_filename_id(template_id)
        file = self.templates_dir / f"{safe_id}.json"
        if not file.exists():
            return None
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ReportTemplate(**data)
        except Exception as e:
            print(f"Error loading report template '{template_id}': {e}")
            return None

    def save_template(self, template: ReportTemplate) -> bool:
        """Save a report template."""
        safe_id = sanitize_filename_id(template.id)
        try:
            file = self.templates_dir / f"{safe_id}.json"
            with open(file, "w", encoding="utf-8") as f:
                json.dump(template.model_dump(), f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving report template '{template.id}': {e}")
            return False

    def delete_template(self, template_id: str) -> bool:
        """Delete a report template."""
        safe_id = sanitize_filename_id(template_id)
        try:
            file = self.templates_dir / f"{safe_id}.json"
            if file.exists():
                file.unlink()
                return True
            return False
        except Exception as e:
            print(f"Error deleting report template '{template_id}': {e}")
            return False

    def load_all_templates(self) -> List[ReportTemplate]:
        """Load all available templates."""
        templates = []
        for stem in self.list_templates():
            tpl = self.load_template(stem)
            if tpl:
                templates.append(tpl)
        return templates


def get_template_manager() -> TemplateManager:
    return TemplateManager()
