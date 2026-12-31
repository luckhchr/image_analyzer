"""
Classification Rules Manager - Load and manage classification rule files
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict

from common.security import sanitize_filename_id


@dataclass
class ClassificationRule:
    """A single classification rule."""
    id: str
    name: str
    conditions: str  # e.g. "lab_l <= 30" or "lab_l > 30 && lab_l <= 70"
    color: str  # hex color
    opacity: float  # 0-1
    priority: int  # lower = evaluated first


@dataclass
class ClassificationConfig:
    """Full classification configuration."""
    name: str
    description: str
    rules: List[ClassificationRule]
    default_overlay_opacity: float = 0.5
    default_segmentation_type: str = "radial_13"

    @classmethod
    def from_dict(cls, data: dict) -> 'ClassificationConfig':
        rules = [
            ClassificationRule(
                id=r.get('id', ''),
                name=r.get('name', ''),
                conditions=r.get('conditions', ''),
                color=r.get('color', '#ffffff'),
                opacity=r.get('opacity', 0.5),
                priority=r.get('priority', 0)
            )
            for r in data.get('rules', [])
        ]
        return cls(
            name=data.get('name', ''),
            description=data.get('description', ''),
            rules=rules,
            default_overlay_opacity=data.get('default_overlay_opacity', 0.5),
            default_segmentation_type=data.get('default_segmentation_type', 'radial_13')
        )

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'description': self.description,
            'rules': [asdict(r) for r in self.rules],
            'default_overlay_opacity': self.default_overlay_opacity,
            'default_segmentation_type': self.default_segmentation_type
        }


class ClassificationManager:
    """Manages classification rule files."""

    _instance: Optional['ClassificationManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.rules_dir = Path(__file__).parent.parent.parent / 'config' / 'classifications'
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True

    def list_configs(self) -> List[str]:
        """List all classification config file stems."""
        return sorted([f.stem for f in self.rules_dir.glob('*.json')])

    def load_config(self, config_id: str) -> Optional[ClassificationConfig]:
        """Load a classification config by ID."""
        safe_id = sanitize_filename_id(config_id)
        file = self.rules_dir / f'{safe_id}.json'
        if not file.exists():
            return None
        try:
            with open(file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return ClassificationConfig.from_dict(data)
        except Exception as e:
            print(f"Error loading classification config '{config_id}': {e}")
            return None

    def save_config(self, config_id: str, config: ClassificationConfig) -> bool:
        """Save a classification config."""
        safe_id = sanitize_filename_id(config_id)
        try:
            file = self.rules_dir / f'{safe_id}.json'
            with open(file, 'w', encoding='utf-8') as f:
                json.dump(config.to_dict(), f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving classification config '{config_id}': {e}")
            return False

    def delete_config(self, config_id: str) -> bool:
        """Delete a classification config."""
        safe_id = sanitize_filename_id(config_id)
        try:
            file = self.rules_dir / f'{safe_id}.json'
            if file.exists():
                file.unlink()
                return True
            return False
        except Exception as e:
            print(f"Error deleting classification config '{config_id}': {e}")
            return False


def get_classification_manager() -> ClassificationManager:
    return ClassificationManager()
