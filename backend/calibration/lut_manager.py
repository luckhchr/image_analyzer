"""
LUT Manager - Save, load, and manage color calibration LUT profiles.
"""

import json
import shutil
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

from common.security import sanitize_filename_id


class LUTManager:
    """Manages saved LUT profiles in config/luts/."""

    _instance: Optional['LUTManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.luts_dir = Path(__file__).parent.parent.parent / 'config' / 'luts'
        self.luts_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True

    def list_luts(self) -> List[Dict[str, Any]]:
        """List all saved LUT profiles with metadata."""
        luts = []
        for f in self.luts_dir.glob('*.json'):
            try:
                with open(f, encoding='utf-8') as fp:
                    data = json.load(fp)
                meta = data.get('metadata', {})
                luts.append({
                    'id': f.stem,
                    'name': meta.get('name', f.stem),
                    'colorchecker_type': meta.get('colorchecker_type', ''),
                    'created_at': meta.get('created_at', ''),
                    'patch_count': meta.get('patch_count', 0),
                    'mean_delta_e00': meta.get('mean_delta_e00', 0),
                    'pixels_per_mm': meta.get('pixels_per_mm', 0),
                    'patch_size_mm': meta.get('patch_size_mm', 0)
                })
            except Exception as e:
                print(f"Error reading LUT {f}: {e}")
        return luts

    def load_lut(self, lut_id: str) -> Optional[Dict[str, Any]]:
        """Load a LUT profile by ID."""
        safe_id = sanitize_filename_id(lut_id)
        file = self.luts_dir / f'{safe_id}.json'
        if not file.exists():
            return None
        try:
            with open(file, encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading LUT '{lut_id}': {e}")
            return None

    def save_lut(self, lut_data: Dict[str, Any],
                  colorchecker_type: str,
                  user_name: str = '',
                  patch_count: int = 0,
                  mean_delta_e00: float = 0,
                  pixels_per_mm: float = 0,
                  patch_size_mm: float = 0,
                  base_image_width: int = 0,
                  base_image_height: int = 0,
                  calibration_image_path: str = '') -> str:
        """
        Save a LUT profile. Returns the generated LUT ID.

        lut_data: The LUT dict (from build_lut_16c)
        colorchecker_type: e.g. 'classic_24'
        user_name: User-provided suffix for the LUT name
        base_image_width/height: Pixel size of the calibration image the
            pixels_per_mm was derived from, used to warn when an evaluated
            image of a different resolution is analyzed with this LUT.
        calibration_image_path: Optional path to the color-checker chart photo
            used for calibration; copied next to the profile so a data package
            can bundle it. Older profiles (no path) simply have no chart image.
        """
        now = datetime.now()
        lut_id = now.strftime('%Y%m%d_%H%M%S')

        # Auto-name
        auto_name = f"{colorchecker_type}_{lut_id}"
        if user_name.strip():
            auto_name += f"_{user_name.strip().replace(' ', '_')}"

        full_data = {
            'metadata': {
                'id': lut_id,
                'name': auto_name,
                'colorchecker_type': colorchecker_type,
                'created_at': now.isoformat(),
                'patch_count': patch_count,
                'mean_delta_e00': mean_delta_e00,
                'pixels_per_mm': pixels_per_mm,
                'patch_size_mm': patch_size_mm,
                'base_image_width': base_image_width,
                'base_image_height': base_image_height
            },
            'lut': lut_data
        }

        file = self.luts_dir / f'{lut_id}.json'
        try:
            with open(file, 'w', encoding='utf-8') as f:
                json.dump(full_data, f, indent=2)
        except Exception as e:
            print(f"Error saving LUT '{lut_id}': {e}")
            return ''

        # Persist the calibration chart image alongside the profile (optional;
        # degrades gracefully to a profile without an image).
        chart_name = self._store_chart_image(lut_id, calibration_image_path)
        if chart_name:
            full_data['metadata']['calibration_image'] = chart_name
            try:
                with open(file, 'w', encoding='utf-8') as f:
                    json.dump(full_data, f, indent=2)
            except Exception as e:
                print(f"Error updating LUT '{lut_id}' chart reference: {e}")

        print(f"Saved LUT '{lut_id}' to {file}")
        return lut_id

    def _store_chart_image(self, lut_id: str, src_path: str) -> str:
        """Copy the calibration chart image next to the LUT profile.

        Returns the stored filename ('{lut_id}_chart<ext>') or '' when the
        source is missing or unreadable.
        """
        if not src_path:
            return ''
        try:
            src = Path(src_path)
            if not src.exists() or not src.is_file():
                return ''
            ext = src.suffix.lower() or '.png'
            dest = self.luts_dir / f'{lut_id}_chart{ext}'
            shutil.copy2(src, dest)
            return dest.name
        except Exception as e:
            print(f"Error storing LUT '{lut_id}' chart image: {e}")
            return ''

    def get_lut_chart_image(self, lut_id: str) -> Optional[Path]:
        """Path to a LUT's stored calibration chart image, or None."""
        try:
            safe_id = sanitize_filename_id(lut_id)
        except ValueError:
            return None
        meta = (self.load_lut(safe_id) or {}).get('metadata', {})
        name = meta.get('calibration_image')
        if name:
            p = self.luts_dir / name
            if p.exists():
                return p
        candidates = list(self.luts_dir.glob(f'{safe_id}_chart.*'))
        return candidates[0] if candidates else None

    def delete_lut(self, lut_id: str) -> bool:
        """Delete a LUT profile (and any stored calibration chart image)."""
        safe_id = sanitize_filename_id(lut_id)
        file = self.luts_dir / f'{safe_id}.json'
        if not file.exists():
            return False
        try:
            file.unlink()
            for chart in self.luts_dir.glob(f'{safe_id}_chart.*'):
                chart.unlink()
            return True
        except Exception as e:
            print(f"Error deleting LUT '{lut_id}': {e}")
            return False


def get_lut_manager() -> LUTManager:
    return LUTManager()
