"""
Preset Manager - Save and load threshold presets from JSON files
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict

from common.security import sanitize_filename_id


@dataclass
class PresetData:
    """Represents a single preset."""
    name: str
    description: str
    color_space: str
    lower_threshold: list
    upper_threshold: list
    min_area: float
    max_area: float
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance: float = 0.0
    shrink_unit: str = "px"
    exclude_sides: bool = False
    object_height_mm: float = 0.0
    camera_height_mm: float = 0.0
    camera_offset_x_mm: float = 0.0
    camera_offset_y_mm: float = 0.0

    # Detection method & settings (new)
    detection_method: str = "threshold"
    canny_settings: Optional[dict] = None
    sam_settings: Optional[dict] = None
    post_processing: Optional[dict] = None

    evaluation_defaults: Optional[dict] = None
    pixel_config: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


class PresetManager:
    """Manages preset files with save/load functionality."""

    _instance: Optional['PresetManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # Find presets directory relative to project root
        import os
        current_dir = Path(__file__).parent.parent.parent / 'config' / 'presets'
        self.presets_dir = current_dir

        # Ensure directory exists
        self.presets_dir.mkdir(parents=True, exist_ok=True)

        self._initialized = True

    def save_preset(self, category: str, preset_id: str, preset_data: PresetData) -> bool:
        """Save a preset to its category file."""
        safe_category = sanitize_filename_id(category)
        try:
            preset_file = self.presets_dir / f"{safe_category}.json"

            # Load existing presets or create new structure
            if preset_file.exists():
                with open(preset_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            else:
                data = {
                    "category": category,
                    "name": category.capitalize(),
                    "description": "",
                    "presets": {}
                }

            # Update or add preset
            data["presets"][preset_id] = preset_data.to_dict()

            # Save back to file
            with open(preset_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)

            print(f"Saved preset '{preset_id}' to {preset_file}")
            return True

        except Exception as e:
            print(f"Error saving preset: {e}")
            return False

    def delete_preset(self, category: str, preset_id: str) -> bool:
        """Delete a preset from its category file."""
        safe_category = sanitize_filename_id(category)
        try:
            preset_file = self.presets_dir / f"{safe_category}.json"

            if not preset_file.exists():
                return False

            with open(preset_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if preset_id in data.get("presets", {}):
                del data["presets"][preset_id]

                with open(preset_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)

                print(f"Deleted preset '{preset_id}' from {preset_file}")
                return True

            return False

        except Exception as e:
            print(f"Error deleting preset: {e}")
            return False

    def list_categories(self) -> list[str]:
        """List all available category files."""
        try:
            categories = []
            for file in self.presets_dir.glob("*.json"):
                if file.stem != "__pycache__":
                    categories.append(file.stem)
            return sorted(categories)
        except Exception as e:
            print(f"Error listing categories: {e}")
            return []


def get_preset_manager() -> PresetManager:
    """Get the singleton preset manager instance."""
    return PresetManager()
