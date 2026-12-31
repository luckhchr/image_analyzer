"""Tests for LUT metadata persistence (base image dimensions for resolution warnings)."""

import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from calibration.lut_manager import get_lut_manager


def test_save_lut_stores_base_image_dimensions():
    """base_image_width/height must be persisted in LUT metadata and readable back."""
    mgr = get_lut_manager()
    lut_data = {"resolution": 16, "shape": [16, 16, 16], "values": []}
    lut_id = mgr.save_lut(
        lut_data,
        "classic_24",
        user_name="tracedim_test",
        patch_count=24,
        mean_delta_e00=1.0,
        pixels_per_mm=6.1976,
        patch_size_mm=21.0,
        base_image_width=4000,
        base_image_height=3000,
    )
    try:
        assert lut_id, "save_lut should return a LUT id"
        data = mgr.load_lut(lut_id)
        assert data is not None, "LUT should load back"
        meta = data["metadata"]
        assert meta["base_image_width"] == 4000
        assert meta["base_image_height"] == 3000
        assert meta["pixels_per_mm"] == 6.1976
    finally:
        mgr.delete_lut(lut_id)


def test_save_lut_defaults_base_dimensions_to_zero():
    """LUTs saved without base dimensions should default to 0 (no false warnings)."""
    mgr = get_lut_manager()
    lut_data = {"resolution": 16, "shape": [16, 16, 16], "values": []}
    lut_id = mgr.save_lut(lut_data, "classic_24", user_name="tracedim_default_test")
    try:
        assert lut_id, "save_lut should return a LUT id"
        data = mgr.load_lut(lut_id)
        assert data is not None
        meta = data["metadata"]
        assert meta["base_image_width"] == 0
        assert meta["base_image_height"] == 0
    finally:
        mgr.delete_lut(lut_id)
