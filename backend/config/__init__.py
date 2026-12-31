"""
Configuration Manager - Loads and manages threshold preset configurations
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ThresholdPreset:
    """Represents a threshold preset configuration."""
    name: str
    description: str
    color_space: str
    lower_threshold: list[int]
    upper_threshold: list[int]
    min_area: float
    max_area: float
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance: float = 0.0
    shrink_unit: str = "px"

    # Detection method & settings (new)
    detection_method: str = "threshold"
    canny_settings: Optional[dict] = None
    post_processing: Optional[dict] = None

    @classmethod
    def from_dict(cls, data: dict) -> 'ThresholdPreset':
        return cls(
            name=data.get('name', ''),
            description=data.get('description', ''),
            color_space=data.get('color_space', 'hsl'),
            lower_threshold=data.get('lower_threshold', [0, 100, 100]),
            upper_threshold=data.get('upper_threshold', [15, 255, 255]),
            min_area=data.get('min_area', 100),
            max_area=data.get('max_area', 1000000),
            shrink_factor=data.get('shrink_factor', 0.0),
            inverse_shrink=data.get('inverse_shrink', False),
            shrink_mode=data.get('shrink_mode', 'percent'),
            shrink_distance=data.get('shrink_distance', 0.0),
            shrink_unit=data.get('shrink_unit', 'px'),
            detection_method=data.get('detection_method', 'threshold'),
            canny_settings=data.get('canny_settings'),
            post_processing=data.get('post_processing'),
        )


# Top-level preset fields persisted on disk but not modeled on ThresholdPreset.
# They must be forwarded verbatim on read so the frontend round-trips them.
# SAFETY NET: tests/test_settings_roundtrip.py asserts each of these survives
# the save -> disk -> read cycle; add new top-level preset fields here.
EXTRA_PRESET_KEYS = (
    'exclude_sides', 'object_height_mm', 'camera_height_mm',
    'camera_offset_x_mm', 'camera_offset_y_mm',
    'sam_settings', 'pixel_config',
)


def _preset_entry(preset: ThresholdPreset, raw: dict) -> dict:
    """Build the API dict for one preset (pure function — unit-tested)."""
    entry = {
        'name': preset.name,
        'description': preset.description,
        'color_space': preset.color_space,
        'lower_threshold': preset.lower_threshold,
        'upper_threshold': preset.upper_threshold,
        'min_area': preset.min_area,
        'max_area': preset.max_area,
        'shrink_factor': preset.shrink_factor,
        'inverse_shrink': preset.inverse_shrink,
        'shrink_mode': preset.shrink_mode,
        'shrink_distance': preset.shrink_distance,
        'shrink_unit': preset.shrink_unit,
        'detection_method': preset.detection_method,
        'canny_settings': preset.canny_settings,
        'post_processing': preset.post_processing,
    }
    if 'evaluation_defaults' in raw:
        entry['evaluation_defaults'] = raw['evaluation_defaults']
    for key in EXTRA_PRESET_KEYS:
        if key in raw:
            entry[key] = raw[key]
    return entry


class ConfigManager:
    """Manages configuration files and presets."""

    _instance: Optional['ConfigManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # Find config directory relative to project root (parent of backend)
        import os
        current_dir = Path(__file__).parent
        self.config_dir = current_dir.parent.parent / 'config'  # Go up from backend/config to project root, then into config
        self.presets_file = self.config_dir / 'threshold_presets.json'
        self.manifest_file = self.config_dir / 'preset_manifest.json'

        self._presets: Dict[str, ThresholdPreset] = {}
        self._default_settings: dict = {}
        self._color_space_info: dict = {}
        self._categories: list[dict] = []
        self._category_presets: dict[str, dict[str, ThresholdPreset]] = {}
        self._raw_category_presets: dict[str, dict[str, dict]] = {}

        self._initialized = True
        self.load_config()
        self.load_categories()

    def load_config(self):
        """Load configuration from JSON file."""
        try:
            if not self.presets_file.exists():
                print(f"Warning: Config file not found at {self.presets_file}")
                return

            with open(self.presets_file, 'r', encoding='utf-8') as f:
                config = json.load(f)

            # Load presets
            for preset_id, preset_data in config.get('presets', {}).items():
                self._presets[preset_id] = ThresholdPreset.from_dict(preset_data)

            # Load default settings
            self._default_settings = config.get('default_settings', {})

            # Load color space info
            self._color_space_info = config.get('color_space_info', {})

            print(f"Loaded {len(self._presets)} threshold presets from config")

        except Exception as e:
            print(f"Error loading config: {e}")

    def load_categories(self):
        """Load preset categories from manifest."""
        try:
            if not self.manifest_file.exists():
                print(f"Warning: Manifest file not found at {self.manifest_file}")
                return

            with open(self.manifest_file, 'r', encoding='utf-8') as f:
                manifest = json.load(f)

            # Load each category's presets
            for category in manifest.get('categories', []):
                category_id = category['id']
                category_file = self.config_dir / category['file']

                if category_file.exists():
                    with open(category_file, 'r', encoding='utf-8') as f:
                        category_data = json.load(f)

                    # Load presets from this category file
                    self._category_presets[category_id] = {}
                    self._raw_category_presets[category_id] = {}
                    for preset_id, preset_data in category_data.get('presets', {}).items():
                        preset = ThresholdPreset.from_dict(preset_data)
                        self._category_presets[category_id][preset_id] = preset
                        self._raw_category_presets[category_id][preset_id] = preset_data

                        full_id = f"{category_id}_{preset_id}"
                        self._presets[full_id] = preset

                    print(f"Loaded {len(self._category_presets[category_id])} presets from category '{category_id}'")

                self._categories.append({
                    'id': category_id,
                    'name': category.get('name', category_id),
                    'description': category.get('description', ''),
                    'preset_count': len(self._category_presets.get(category_id, {}))
                })

            print(f"Loaded {len(self._categories)} preset categories")

        except Exception as e:
            print(f"Error loading categories: {e}")

    def get_preset(self, preset_id: str) -> Optional[ThresholdPreset]:
        """Get a preset by ID (with or without category prefix)."""
        return self._presets.get(preset_id)

    def list_categories(self) -> list[dict]:
        """List all available preset categories."""
        return self._categories

    def get_category_presets(self, category_id: str) -> dict[str, dict]:
        """Get all presets in a specific category."""
        if category_id not in self._category_presets:
            return {}

        result = {}
        for preset_id, preset in self._category_presets[category_id].items():
            raw = self._raw_category_presets.get(category_id, {}).get(preset_id, {})
            result[preset_id] = _preset_entry(preset, raw)
        return result

    def list_presets(self) -> Dict[str, dict]:
        """List all available presets with their metadata."""
        return {
            preset_id: {
                'name': preset.name,
                'description': preset.description,
                'color_space': preset.color_space,
                'lower_threshold': preset.lower_threshold,
                'upper_threshold': preset.upper_threshold,
                'min_area': preset.min_area,
                'max_area': preset.max_area
            }
            for preset_id, preset in self._presets.items()
        }

    def get_default_settings(self) -> dict:
        """Get default threshold settings."""
        return self._default_settings

    def get_color_space_info(self, color_space: str) -> Optional[dict]:
        """Get information about a color space."""
        return self._color_space_info.get(color_space)

    def reload_category(self, category_id: str) -> bool:
        """Reload a single category's presets from disk."""
        try:
            # Find the file for this category in manifest data
            import json as _json
            if not self.manifest_file.exists():
                print(f"Warning: Manifest file not found at {self.manifest_file}")
                return False

            with open(self.manifest_file, 'r', encoding='utf-8') as f:
                manifest = _json.load(f)

            category_entry = None
            for cat in manifest.get('categories', []):
                if cat['id'] == category_id:
                    category_entry = cat
                    break

            if not category_entry:
                print(f"Warning: Category '{category_id}' not found in manifest")
                return False

            category_file = self.config_dir / category_entry['file']
            if not category_file.exists():
                print(f"Warning: Category file not found at {category_file}")
                return False

            with open(category_file, 'r', encoding='utf-8') as f:
                category_data = _json.load(f)

            self._category_presets[category_id] = {}
            self._raw_category_presets[category_id] = {}
            for preset_id, preset_data in category_data.get('presets', {}).items():
                preset = ThresholdPreset.from_dict(preset_data)
                self._category_presets[category_id][preset_id] = preset
                self._raw_category_presets[category_id][preset_id] = preset_data

                full_id = f"{category_id}_{preset_id}"
                self._presets[full_id] = preset

            print(f"Reloaded {len(self._category_presets[category_id])} presets for category '{category_id}'")
            return True

        except Exception as e:
            print(f"Error reloading category '{category_id}': {e}")
            return False


def get_config_manager() -> ConfigManager:
    """Get the singleton config manager instance."""
    return ConfigManager()
