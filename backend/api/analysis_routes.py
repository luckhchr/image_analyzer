"""
Image Analysis API Routes
"""

import hashlib
import logging
import os
from pathlib import Path
from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Optional, List, Dict, Any, Tuple, Literal
import cv2
import numpy as np
import base64
from pydantic import BaseModel, Field

router = APIRouter()
logger = logging.getLogger(__name__)

# Cached AI model instances (loaded once, reused across requests)
_sam_detector_cache: Dict[str, Any] = {}
_detector_cache: Dict[str, Any] = {}


def _get_sam_detector(model_name: str, min_area: float, max_area: float, mask_threshold: float):
    """Get or create a cached SAM detector instance."""
    from analysis.detection.nanosam_detector import NanoSAMDetector
    from analysis.detection.model_factory import AIModelFactory

    if model_name not in _sam_detector_cache:
        encoder_path, decoder_path = AIModelFactory.get_sam_paths(model_name)
        _sam_detector_cache[model_name] = NanoSAMDetector(
            encoder_path=encoder_path,
            decoder_path=decoder_path,
        )
    det = _sam_detector_cache[model_name]
    # Update per-request settings (detector reuses ONNX sessions)
    det.min_area = min_area
    det.max_area = max_area
    det.mask_threshold = mask_threshold
    return det


def _get_detector(name: str, confidence_threshold: float):
    """Get or create a cached object detector by registry name (RF-DETR)."""
    from analysis.detection.model_factory import AIModelFactory

    if name not in _detector_cache:
        try:
            path = AIModelFactory.get_detector_path(name)
        except ValueError as e:
            raise HTTPException(status_code=503, detail=str(e))
        if not os.path.isfile(path):
            raise HTTPException(status_code=503, detail=f"Detector model not found: {path}")
        from analysis.detection.transformer_detector import TransformerDetector
        _detector_cache[name] = TransformerDetector(model_path=path)
    det = _detector_cache[name]
    det.confidence_threshold = confidence_threshold
    return det


def _classes_for_prompt(detector: Any, text_prompt: Optional[str]) -> Optional[List[int]]:
    """Map a text prompt to class IDs using the detector's own class list."""
    if not text_prompt:
        return None
    if hasattr(detector, "resolve_prompt_classes"):
        return detector.resolve_prompt_classes(text_prompt)
    return None


class ThresholdRequest(BaseModel):
    """Request for threshold-based detection."""
    image_path: str
    color_space: str = "hsl"  # rgb, hsl, lab, gray
    lower_threshold: List[int] = [0, 100, 100]
    upper_threshold: List[int] = [15, 255, 255]
    min_area: float = 100.0
    max_area: float = 1000000.0
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance_px: float = 0.0
    include_intermediate_masks: bool = False


class ThresholdPresetRequest(BaseModel):
    """Request using preset thresholds."""
    image_path: str
    preset: str
    include_intermediate_masks: bool = False
    # Optional overrides resolved client-side (mm -> px for distance shrink).
    shrink_mode: Optional[str] = None
    shrink_distance_px: Optional[float] = None


class ApplyLutImageRequest(BaseModel):
    """Request to create a LUT-corrected copy of an uploaded image."""
    image_path: str
    lut_id: str = Field(..., min_length=1, max_length=100)


class CannyRequest(BaseModel):
    """Request for Canny edge-based detection."""
    image_path: str
    blur_kernel_size: int = 5
    canny_threshold1: int = 50
    canny_threshold2: int = 150
    aperture_size: int = 3
    morph_kernel_size: int = 3
    min_area: float = 100.0
    max_area: float = 1000000.0
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance_px: float = 0.0
    include_intermediate_masks: bool = False


class WatershedRequest(BaseModel):
    """Request for watershed-based detection (threshold + distance transform)."""
    image_path: str
    color_space: str = "hsl"
    lower_threshold: List[int] = [0, 100, 100]
    upper_threshold: List[int] = [15, 255, 255]
    opening_kernel_size: int = 5
    marker_min_distance: int = 30
    min_basin_area: float = 100.0
    max_area: float = 1000000.0
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance_px: float = 0.0
    include_intermediate_masks: bool = False


class ShapeFilterRequest(BaseModel):
    """Request to apply shape-based filtering on existing contour points."""
    contours: List[List[Dict[str, int]]]  # Each contour is a list of {x, y} dicts
    min_circularity: Optional[float] = None
    min_solidity: Optional[float] = None
    min_extent: Optional[float] = None


class HullCleanRequest(BaseModel):
    """Request to apply convex hull cleanup on existing contours."""
    contours: List[List[Dict[str, int]]]  # Each contour is a list of {x, y} dicts
    tolerance_px: int = 5


class SAMDetectRequest(BaseModel):
    """Request for AI-based segmentation (SAM-compatible models)."""
    image_path: str
    mode: str = "grounded"  # grounded | refine | manual

    # Grounded mode — text prompt → detector bboxes → SAM masks
    text_prompt: Optional[str] = None          # e.g. "coffee bean, nut"
    detector_name: str = "rfdetr"              # object detector (RF-DETR)

    # Refine mode — existing detections → bounding boxes → SAM masks
    source_bboxes: Optional[List[List[int]]] = None  # [[x1,y1,x2,y2], ...]

    # Manual mode — single bbox or point prompts from user drawing
    manual_bbox: Optional[List[int]] = None     # [x1, y1, x2, y2]
    point_coords: Optional[List[List[int]]] = None  # [[x, y], ...]
    point_labels: Optional[List[int]] = None      # [0=bg, 1=fg, ...]

    model_name: str = "mobilenanosam"
    confidence_threshold: float = 0.25
    min_area: float = 500.0
    max_area: float = 1000000.0
    mask_threshold: float = 0.0
    include_intermediate_masks: bool = False


class ObjectDetectRequest(BaseModel):
    """Request for standalone object detection (without SAM refinement)."""
    image_path: str
    text_prompt: Optional[str] = None
    confidence_threshold: float = 0.25
    min_area: float = 100.0
    max_area: float = 1000000.0
    detector_name: str = "rfdetr"  # object detector (RF-DETR)


class SavePresetRequest(BaseModel):
    """Request to save or update a threshold preset."""
    preset_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = ""
    category: str = "colors"
    color_space: str = "hsl"
    lower_threshold: List[int] = [0, 100, 100]
    upper_threshold: List[int] = [15, 255, 255]
    min_area: float = 100.0
    max_area: float = 1000000.0
    shrink_factor: float = 0.0
    inverse_shrink: bool = False
    shrink_mode: str = "percent"
    shrink_distance: float = 0.0
    shrink_unit: str = "px"

    # Exclude sides + camera geometry
    exclude_sides: bool = False
    object_height_mm: float = 0.0
    camera_height_mm: float = 0.0
    camera_offset_x_mm: float = 0.0
    camera_offset_y_mm: float = 0.0

    # Detection method & settings (new)
    detection_method: Optional[str] = "threshold"
    canny_settings: Optional[Dict[str, Any]] = None
    sam_settings: Optional[Dict[str, Any]] = None
    post_processing: Optional[Dict[str, Any]] = None

    evaluation_defaults: Optional[Dict[str, Any]] = None
    pixel_config: Optional[Dict[str, Any]] = None


class UpdatePresetRequest(BaseModel):
    """Partial update for an existing preset — all fields optional."""
    name: Optional[str] = None
    description: Optional[str] = None
    color_space: Optional[str] = None
    lower_threshold: Optional[List[int]] = None
    upper_threshold: Optional[List[int]] = None
    min_area: Optional[float] = None
    max_area: Optional[float] = None
    shrink_factor: Optional[float] = None
    inverse_shrink: Optional[bool] = None
    shrink_mode: Optional[str] = None
    shrink_distance: Optional[float] = None
    shrink_unit: Optional[str] = None

    # Exclude sides + camera geometry
    exclude_sides: Optional[bool] = None
    object_height_mm: Optional[float] = None
    camera_height_mm: Optional[float] = None
    camera_offset_x_mm: Optional[float] = None
    camera_offset_y_mm: Optional[float] = None

    # Detection method & settings (new)
    detection_method: Optional[str] = None
    canny_settings: Optional[Dict[str, Any]] = None
    sam_settings: Optional[Dict[str, Any]] = None
    post_processing: Optional[Dict[str, Any]] = None

    evaluation_defaults: Optional[Dict[str, Any]] = None
    pixel_config: Optional[Dict[str, Any]] = None


def _validate_image_path(image_path: str) -> str:
    """Validate that image_path is within the allowed upload directory."""
    from common.security import AllowedPathValidator, get_uploads_dir

    validator = AllowedPathValidator(get_uploads_dir())
    resolved = validator.validate(image_path)
    return str(resolved)


def _format_detection_results(detections) -> List[Dict[str, Any]]:
    """Convert DetectionResult objects to serializable dicts."""
    results = []
    for det in detections:
        contour_points = []
        if hasattr(det, "contour") and det.contour is not None:
            contour = det.contour.reshape(-1, 2)
            step = max(1, len(contour) // 500)
            for pt in contour[::step]:
                contour_points.append({"x": int(pt[0]), "y": int(pt[1])})

        inner_contour_points = []
        if hasattr(det, "inner_contour") and det.inner_contour is not None:
            inner_contour = det.inner_contour.reshape(-1, 2)
            step = max(1, len(inner_contour) // 500)
            for pt in inner_contour[::step]:
                inner_contour_points.append({"x": int(pt[0]), "y": int(pt[1])})

        results.append({
            "object_id": det.object_id,
            "bounding_box": {
                "x": det.bounding_box[0],
                "y": det.bounding_box[1],
                "width": det.bounding_box[2],
                "height": det.bounding_box[3],
            },
            "contour_points": contour_points,
            "inner_contour_points": inner_contour_points,
            "centroid": {
                "x": round(det.centroid[0], 2) if det.centroid else None,
                "y": round(det.centroid[1], 2) if det.centroid else None,
            },
            "area": float(det.area),
            "confidence": float(det.confidence),
        })
    return results


def _convert_thresholds(color_space: str, lower: list, upper: list):
    """Convert user-space thresholds to OpenCV internal representation.

    Returns (lower_cv, upper_cv) and a flag indicating if LCH hue-wrap was applied
    so the caller knows whether to set ranges manually.
    """
    from analysis.detection.threshold_detector import ColorSpace, ThresholdDetector

    lch_hue_wrapped = False

    if color_space in ("hsl", "hsv"):
        lower_cv = [
            int(lower[0] / 2),
            int((lower[1] / 100) * 255),
            int((lower[2] / 100) * 255),
        ]
        upper_cv = [
            int(upper[0] / 2),
            int((upper[1] / 100) * 255),
            int((upper[2] / 100) * 255),
        ]
    elif color_space == "lch":
        lower_cv = [
            int(lower[0] * 2.55),
            int(lower[1] * (255 / 150)),
            int(lower[2] * (255 / 360)),
        ]
        upper_cv = [
            int(upper[0] * 2.55),
            int(upper[1] * (255 / 150)),
            int(upper[2] * (255 / 360)),
        ]
        hue_lower = lower[2]
        hue_upper = upper[2]
        if hue_lower > hue_upper:
            lch_hue_wrapped = True
    else:
        lower_cv = lower
        upper_cv = upper

    return lower_cv, upper_cv, lch_hue_wrapped


def _setup_detector_with_thresholds(detector, color_space: str, lower: list, upper: list):
    """Configure a ThresholdDetector with the given color space and thresholds.

    Handles HSL->HSV conversion and LCH hue wrapping.  Returns True if
    LCH dual-range was already applied (caller should skip set_threshold_range).
    """
    from analysis.detection.threshold_detector import ColorSpace

    lower_cv, upper_cv, lch_hue_wrapped = _convert_thresholds(
        color_space, list(lower), list(upper)
    )

    if lch_hue_wrapped:
        detector.set_color_space(ColorSpace.LCH)
        range1_lower = (lower_cv[0], lower_cv[1], int(_convert_thresholds(color_space, [0, 0, lower[2]])[0][2]))
        range1_upper = (upper_cv[0], upper_cv[1], 255)
        range2_lower = (lower_cv[0], lower_cv[1], 0)
        range2_upper = (upper_cv[0], upper_cv[1], int(_convert_thresholds(color_space, [0, 0, upper[2]])[0][2]))
        detector.set_threshold_range(lower=range1_lower, upper=range1_upper)
        detector.add_threshold_range(lower=range2_lower, upper=range2_upper)
        return True

    color_space_map = {
        "rgb": ColorSpace.RGB,
        "hsl": ColorSpace.HSV,
        "hsv": ColorSpace.HSV,
        "lab": ColorSpace.LAB,
        "lch": ColorSpace.LCH,
        "gray": ColorSpace.GRAY,
    }
    detector.set_color_space(color_space_map.get(color_space, ColorSpace.HSV))
    detector.set_threshold_range(lower=tuple(lower_cv), upper=tuple(upper_cv))
    return False


@router.post("/detect/threshold")
async def detect_threshold(request: ThresholdRequest):
    """Run threshold-based object detection on image."""
    try:
        from analysis.detection.threshold_detector import (
            ThresholdDetector,
            ColorSpace,
            DetectionResult,
        )

        # Validate and resolve path
        safe_path = _validate_image_path(request.image_path)

        logger.info("Processing detection request for %s", safe_path)

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        detector = ThresholdDetector()
        _setup_detector_with_thresholds(
            detector, request.color_space, request.lower_threshold, request.upper_threshold
        )
        detector.set_area_filter(request.min_area, request.max_area)
        detector.set_shrink_factor(request.shrink_factor)
        detector.set_inverse_shrink(request.inverse_shrink)
        detector.set_shrink_mode(request.shrink_mode)
        detector.set_shrink_distance_px(request.shrink_distance_px)

        output = detector.detect(image, include_intermediate_masks=request.include_intermediate_masks)
        results = _format_detection_results(output.detections)

        response: Dict[str, Any] = {
            "success": True,
            "detections_count": len(results),
            "detections": results,
        }
        if request.include_intermediate_masks and output.intermediate_masks:
            response["intermediate_masks"] = [
                {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                for m in output.intermediate_masks
            ]

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail="Detection processing failed. Please try again.")


@router.post("/lut/apply-to-image")
def apply_lut_to_image_route(request: ApplyLutImageRequest):
    """Create a LUT-corrected copy of an uploaded image.

    The corrected file is stored inside the uploads directory and is a
    drop-in replacement for the original: every detection/measurement
    endpoint accepts its path. The filename is deterministic
    ({source_stem}__lut_{lut_id}.png), so repeat calls are idempotent and
    return the cached file instead of re-converting.
    """
    try:
        from calibration.lut_manager import get_lut_manager
        from calibration.colorchecker_calibrator import apply_lut_to_image
        from common.security import AllowedPathValidator, get_uploads_dir, sanitize_filename_id

        safe_path = _validate_image_path(request.image_path)
        src = Path(safe_path)
        if not src.is_file():
            raise HTTPException(status_code=404, detail="Image not found")

        data = get_lut_manager().load_lut(request.lut_id)
        lut = (data or {}).get("lut") if isinstance(data, dict) else None
        if not isinstance(lut, dict) or not lut.get("deltas"):
            raise HTTPException(status_code=404, detail=f"LUT '{request.lut_id}' not found")

        try:
            lut_suffix = sanitize_filename_id(request.lut_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid LUT id")

        image = cv2.imread(str(src))
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        out_path = src.with_name(f"{src.stem}__lut_{lut_suffix}.png")
        if not out_path.is_file():
            converted = apply_lut_to_image(image, lut)
            if not cv2.imwrite(str(out_path), converted):
                raise HTTPException(status_code=500, detail="Failed to write converted image")

        # Re-confine the output to the uploads dir before exposing its path
        resolved = AllowedPathValidator(get_uploads_dir()).validate(str(out_path))
        height, width = image.shape[:2]
        # Content hash of the exact corrected bytes: report traceability shows
        # the id/hash of the corrected file (the one bundled in data packages).
        sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return {
            "success": True,
            "filename": out_path.name,
            "width": width,
            "height": height,
            "format": "png",
            "path": str(resolved),
            # Distinct from the source uuid: report entries collected from the
            # original image must keep resampling from the original, while the
            # converted image identifies its own (derived) working copy.
            "uuid": out_path.stem,
            "sha256": sha256,
            "url": f"/api/v1/acquire/image/{out_path.name}",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("LUT image conversion failed")
        raise HTTPException(status_code=500, detail="LUT image conversion failed. Please try again.")


@router.post("/presets/reload")
async def reload_presets(category: Optional[str] = None):
    """Force reload preset cache from disk."""
    try:
        from config import get_config_manager

        cm = get_config_manager()

        if category:
            success = cm.reload_category(category)
            return {
                "success": success,
                "message": f"Category '{category}' reloaded"
                if success
                else f"Failed to reload '{category}'",
            }
        else:
            results = []
            for cat in cm.list_categories():
                cid = cat["id"]
                ok = cm.reload_category(cid)
                results.append({"category": cid, "success": ok})
            return {"success": True, "results": results}
    except Exception as e:
        logger.exception("Preset reload failed")
        raise HTTPException(status_code=500, detail="Failed to reload presets.")


@router.get("/presets")
async def list_presets(category: Optional[str] = None):
    """List all available threshold presets, optionally filtered by category."""
    try:
        from config import get_config_manager

        config = get_config_manager()

        if category:
            presets = config.get_category_presets(category)
            return {"success": True, "category": category, "presets": presets}

        return {
            "success": True,
            "categories": config.list_categories(),
            "default_category": "colors",
            "presets": config.list_presets(),
            "color_space_info": config._color_space_info,
        }
    except Exception as e:
        logger.exception("Failed to list presets")
        raise HTTPException(status_code=500, detail="Failed to list presets.")


@router.get("/categories")
async def list_categories():
    """List all preset categories."""
    try:
        from config import get_config_manager

        config = get_config_manager()

        return {
            "success": True,
            "categories": config.list_categories(),
            "default_category": "colors",
        }
    except Exception as e:
        logger.exception("Failed to list categories")
        raise HTTPException(status_code=500, detail="Failed to list categories.")


@router.post("/presets/save")
async def save_preset(request: SavePresetRequest):
    """Save or update a preset with current settings."""
    try:
        from config.preset_manager import get_preset_manager, PresetData

        manager = get_preset_manager()

        preset_data = PresetData(
            name=request.name,
            description=request.description,
            color_space=request.color_space,
            lower_threshold=request.lower_threshold,
            upper_threshold=request.upper_threshold,
            min_area=request.min_area,
            max_area=request.max_area,
            shrink_factor=request.shrink_factor,
            inverse_shrink=request.inverse_shrink,
            shrink_mode=request.shrink_mode,
            shrink_distance=request.shrink_distance,
            shrink_unit=request.shrink_unit,
            exclude_sides=request.exclude_sides,
            object_height_mm=request.object_height_mm,
            camera_height_mm=request.camera_height_mm,
            camera_offset_x_mm=request.camera_offset_x_mm,
            camera_offset_y_mm=request.camera_offset_y_mm,
            detection_method=request.detection_method or "threshold",
            canny_settings=request.canny_settings,
            sam_settings=request.sam_settings,
            post_processing=request.post_processing,
            evaluation_defaults=request.evaluation_defaults,
            pixel_config=request.pixel_config,
        )

        logger.info("Saving preset '%s' to category '%s'", request.preset_id, request.category)

        success = manager.save_preset(request.category, request.preset_id, preset_data)

        if success:
            from config import get_config_manager

            cm = get_config_manager()
            cm.reload_category(request.category)

            return {
                "success": True,
                "message": f"Preset '{request.name or request.preset_id}' saved successfully",
                "category": request.category,
                "preset_id": request.preset_id,
                "is_new": False,
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to save preset")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to save preset '%s'", request.preset_id)
        raise HTTPException(status_code=500, detail="Failed to save preset.")


@router.put("/presets/{category}/{preset_id}")
async def update_preset(category: str, preset_id: str, request: UpdatePresetRequest):
    """Update an existing preset."""
    try:
        from config.preset_manager import get_preset_manager, PresetData

        manager = get_preset_manager()

        # Check if preset exists first
        from config import get_config_manager

        config = get_config_manager()
        existing_presets = config.get_category_presets(category)

        if preset_id not in existing_presets:
            raise HTTPException(
                status_code=404, detail=f"Preset '{preset_id}' not found"
            )

        existing = existing_presets[preset_id]

        preset_data = PresetData(
            name=request.name if request.name is not None else existing["name"],
            description=(
                request.description
                if request.description is not None
                else existing.get("description", "")
            ),
            color_space=(
                request.color_space
                if request.color_space is not None
                else existing["color_space"]
            ),
            lower_threshold=(
                request.lower_threshold
                if request.lower_threshold is not None
                else existing["lower_threshold"]
            ),
            upper_threshold=(
                request.upper_threshold
                if request.upper_threshold is not None
                else existing["upper_threshold"]
            ),
            min_area=(
                request.min_area if request.min_area is not None else existing["min_area"]
            ),
            max_area=(
                request.max_area
                if request.max_area is not None
                else existing.get("max_area", 1000000)
            ),
            shrink_factor=request.shrink_factor if request.shrink_factor is not None else 0.0,
            inverse_shrink=(
                request.inverse_shrink
                if request.inverse_shrink is not None
                else False
            ),
            shrink_mode=(
                request.shrink_mode
                if request.shrink_mode is not None
                else existing.get("shrink_mode", "percent")
            ),
            shrink_distance=(
                request.shrink_distance
                if request.shrink_distance is not None
                else existing.get("shrink_distance", 0.0)
            ),
            shrink_unit=(
                request.shrink_unit
                if request.shrink_unit is not None
                else existing.get("shrink_unit", "px")
            ),
            exclude_sides=(
                request.exclude_sides
                if request.exclude_sides is not None
                else existing.get("exclude_sides", False)
            ),
            object_height_mm=(
                request.object_height_mm
                if request.object_height_mm is not None
                else existing.get("object_height_mm", 0.0)
            ),
            camera_height_mm=(
                request.camera_height_mm
                if request.camera_height_mm is not None
                else existing.get("camera_height_mm", 0.0)
            ),
            camera_offset_x_mm=(
                request.camera_offset_x_mm
                if request.camera_offset_x_mm is not None
                else existing.get("camera_offset_x_mm", 0.0)
            ),
            camera_offset_y_mm=(
                request.camera_offset_y_mm
                if request.camera_offset_y_mm is not None
                else existing.get("camera_offset_y_mm", 0.0)
            ),
            detection_method=(
                request.detection_method
                if request.detection_method is not None
                else existing.get("detection_method", "threshold")
            ),
            canny_settings=(
                request.canny_settings
                if request.canny_settings is not None
                else existing.get("canny_settings")
            ),
            sam_settings=(
                request.sam_settings
                if request.sam_settings is not None
                else existing.get("sam_settings")
            ),
            post_processing=(
                request.post_processing
                if request.post_processing is not None
                else existing.get("post_processing")
            ),
            evaluation_defaults=(
                request.evaluation_defaults
                if request.evaluation_defaults is not None
                else existing.get("evaluation_defaults")
            ),
            pixel_config=(
                request.pixel_config
                if request.pixel_config is not None
                else existing.get("pixel_config")
            ),
        )

        success = manager.save_preset(category, preset_id, preset_data)

        if success:
            from config import get_config_manager

            cm = get_config_manager()
            cm.reload_category(category)

            return {
                "success": True,
                "message": f"Preset '{preset_id}' updated successfully",
                "category": category,
                "preset_id": preset_id,
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to update preset")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to update preset '%s'", preset_id)
        raise HTTPException(status_code=500, detail="Failed to update preset.")


@router.delete("/presets/{category}/{preset_id}")
async def delete_preset(category: str, preset_id: str):
    """Delete a preset."""
    try:
        from config.preset_manager import get_preset_manager

        manager = get_preset_manager()
        success = manager.delete_preset(category, preset_id)

        if success:
            from config import get_config_manager

            cm = get_config_manager()
            cm.reload_category(category)

            return {
                "success": True,
                "message": f"Preset '{preset_id}' deleted successfully",
            }
        else:
            raise HTTPException(status_code=404, detail="Preset not found")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to delete preset '%s'", preset_id)
        raise HTTPException(status_code=500, detail="Failed to delete preset.")


@router.get("/presets/{preset_id}")
async def get_preset(preset_id: str):
    """Get a specific preset by ID."""
    try:
        from config import get_config_manager

        config = get_config_manager()

        preset = config.get_preset(preset_id)
        if not preset:
            raise HTTPException(
                status_code=404, detail=f"Preset '{preset_id}' not found"
            )

        return {
            "success": True,
            "preset_id": preset_id,
            **config.list_presets()[preset_id],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to get preset '%s'", preset_id)
        raise HTTPException(status_code=500, detail="Failed to retrieve preset.")


@router.post("/detect/threshold/preset")
async def detect_threshold_preset(request: ThresholdPresetRequest):
    """Run detection using preset thresholds."""
    try:
        from analysis.detection.threshold_detector import (
            ThresholdDetector,
            ColorSpace,
        )

        # Validate and resolve path
        safe_path = _validate_image_path(request.image_path)

        from config import get_config_manager

        config = get_config_manager()

        preset = config.get_preset(request.preset)
        if not preset:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset '{request.preset}'. Available presets: {list(config.list_presets().keys())}",
            )

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        detector = ThresholdDetector()
        _setup_detector_with_thresholds(
            detector, preset.color_space, preset.lower_threshold, preset.upper_threshold
        )
        detector.set_area_filter(preset.min_area, preset.max_area)
        # Preset shrink, honoring client-resolved overrides (mm is converted to
        # pixels by the client, since the server has no pixels-per-mm).
        preset_shrink_mode = (request.shrink_mode or getattr(preset, "shrink_mode", "percent") or "percent")
        if request.shrink_distance_px is not None:
            preset_shrink_distance_px = request.shrink_distance_px
        elif preset_shrink_mode == "distance":
            preset_shrink_distance_px = getattr(preset, "shrink_distance", 0.0) or 0.0
        else:
            preset_shrink_distance_px = 0.0
        detector.set_shrink_factor(preset.shrink_factor)
        detector.set_inverse_shrink(preset.inverse_shrink)
        detector.set_shrink_mode(preset_shrink_mode)
        detector.set_shrink_distance_px(preset_shrink_distance_px)

        output = detector.detect(image, include_intermediate_masks=request.include_intermediate_masks)
        results = _format_detection_results(output.detections)

        response: Dict[str, Any] = {
            "success": True,
            "preset": request.preset,
            "detections_count": len(results),
            "detections": results,
        }
        if request.include_intermediate_masks and output.intermediate_masks:
            response["intermediate_masks"] = [
                {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                for m in output.intermediate_masks
            ]

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Preset detection failed")
        raise HTTPException(status_code=500, detail="Detection processing failed. Please try again.")


@router.post("/detect/canny")
async def detect_canny(request: CannyRequest):
    """Run Canny edge-based object detection."""
    try:
        from analysis.detection.canny_detector import CannyDetector

        safe_path = _validate_image_path(request.image_path)
        logger.info("Processing canny detection request for %s", safe_path)

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        detector = CannyDetector(
            blur_kernel_size=request.blur_kernel_size,
            canny_threshold1=request.canny_threshold1,
            canny_threshold2=request.canny_threshold2,
            aperture_size=request.aperture_size,
            morph_kernel_size=request.morph_kernel_size,
            min_area=request.min_area,
            max_area=request.max_area,
            shrink_factor=request.shrink_factor,
            inverse_shrink=request.inverse_shrink,
            shrink_mode=request.shrink_mode,
            shrink_distance_px=request.shrink_distance_px,
        )

        output = detector.detect(image, include_intermediate_masks=request.include_intermediate_masks)
        results = _format_detection_results(output.detections)

        response: Dict[str, Any] = {
            "success": True,
            "detections_count": len(results),
            "detections": results,
        }
        if request.include_intermediate_masks and output.intermediate_masks:
            response["intermediate_masks"] = [
                {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                for m in output.intermediate_masks
            ]

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Canny detection failed")
        raise HTTPException(status_code=500, detail="Detection processing failed. Please try again.")


@router.post("/detect/watershed")
async def detect_watershed(request: WatershedRequest):
    """Run watershed-based object detection (threshold + distance transform)."""
    try:
        from analysis.detection.watershed_detector import WatershedDetector

        safe_path = _validate_image_path(request.image_path)
        logger.info("Processing watershed detection request for %s", safe_path)

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        # Convert user-space thresholds to OpenCV representation
        lower_cv, upper_cv, _ = _convert_thresholds(
            request.color_space, list(request.lower_threshold), list(request.upper_threshold)
        )

        detector = WatershedDetector(
            color_space=request.color_space,
            lower_threshold=tuple(lower_cv),
            upper_threshold=tuple(upper_cv),
            opening_kernel_size=request.opening_kernel_size,
            marker_min_distance=request.marker_min_distance,
            min_basin_area=request.min_basin_area,
            max_area=request.max_area,
            shrink_factor=request.shrink_factor,
            inverse_shrink=request.inverse_shrink,
            shrink_mode=request.shrink_mode,
            shrink_distance_px=request.shrink_distance_px,
        )

        output = detector.detect(image, include_intermediate_masks=request.include_intermediate_masks)
        results = _format_detection_results(output.detections)

        response: Dict[str, Any] = {
            "success": True,
            "detections_count": len(results),
            "detections": results,
        }
        if request.include_intermediate_masks and output.intermediate_masks:
            response["intermediate_masks"] = [
                {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                for m in output.intermediate_masks
            ]

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Watershed detection failed")
        raise HTTPException(status_code=500, detail="Detection processing failed. Please try again.")


@router.post("/postprocess/shape_filter")
async def postprocess_shape_filter(request: ShapeFilterRequest):
    """Apply shape-based filtering on existing contour points."""
    try:
        from analysis.detection.postprocessing import filter_by_shape

        # Convert list of {x, y} dicts to numpy contour arrays
        contours = []
        for pt_list in request.contours:
            pts = np.array([[p["x"], p["y"]] for p in pt_list], dtype=np.int32).reshape(-1, 1, 2)
            contours.append(pts)

        filtered_contours, all_scores = filter_by_shape(
            contours,
            min_circularity=request.min_circularity,
            min_solidity=request.min_solidity,
            min_extent=request.min_extent,
        )

        # Convert back to serializable format
        result_contours = []
        for contour in filtered_contours:
            pts = contour.reshape(-1, 2)
            result_contours.append([{"x": int(p[0]), "y": int(p[1])} for p in pts])

        return {
            "success": True,
            "filtered_count": len(result_contours),
            "total_input": len(request.contours),
            "contours": result_contours,
            "shape_scores": all_scores,
        }

    except Exception as e:
        logger.exception("Shape filter post-processing failed")
        raise HTTPException(status_code=500, detail="Post-processing failed.")


@router.post("/postprocess/hull_clean")
async def postprocess_hull_clean(request: HullCleanRequest):
    """Apply convex hull cleanup on existing contours."""
    try:
        from analysis.detection.postprocessing import hull_cleanup

        result_contours = []
        for pt_list in request.contours:
            pts = np.array([[p["x"], p["y"]] for p in pt_list], dtype=np.int32).reshape(-1, 1, 2)
            cleaned = hull_cleanup(pts, tolerance_px=request.tolerance_px)

            pts_cleaned = cleaned.reshape(-1, 2)
            result_contours.append([{"x": int(p[0]), "y": int(p[1])} for p in pts_cleaned])

        return {
            "success": True,
            "contours": result_contours,
        }

    except Exception as e:
        logger.exception("Hull cleanup post-processing failed")
        raise HTTPException(status_code=500, detail="Post-processing failed.")


@router.post("/detect/sam")
async def detect_sam(request: SAMDetectRequest):
    """Run AI-based segmentation using SAM-compatible model.

    Three modes:
      - grounded: text prompt → detector bboxes → SAM masks
      - refine: existing detection bboxes → SAM masks (refines contours)
      - manual: user-drawn bbox or point prompts → SAM mask
    """
    try:
        safe_path = _validate_image_path(request.image_path)
        logger.info("Processing SAM detection request for %s (mode=%s)", safe_path, request.mode)

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        detector = _get_sam_detector(
            model_name=request.model_name,
            min_area=request.min_area,
            max_area=request.max_area,
            mask_threshold=request.mask_threshold,
        )

        bboxes: List[Tuple[int, int, int, int]] = []

        if request.mode == "grounded":
            obj_detector = _get_detector(request.detector_name, request.confidence_threshold)

            # Map text prompt to the detector's own class list
            text_class_ids = _classes_for_prompt(obj_detector, request.text_prompt)
            if text_class_ids is not None:
                logger.info(
                    "Text prompt '%s' → matched %s classes: %s",
                    request.text_prompt, request.detector_name,
                    [(i, obj_detector.get_class_name(i)) for i in text_class_ids] or "none",
                )

            obj_results = obj_detector.detect(image, class_ids=text_class_ids)
            logger.info("%s found %d detections", request.detector_name, len(obj_results))
            for r in obj_results[:5]:
                cls_name = obj_detector.get_class_name(r[5])
                logger.info("  %s: bbox=(%d,%d,%d,%d) conf=%.3f class=%s", request.detector_name, r[0], r[1], r[2], r[3], r[4], cls_name)
            bboxes = [(r[0], r[1], r[2], r[3]) for r in obj_results]

        elif request.mode == "refine":
            if not request.source_bboxes:
                raise HTTPException(
                    status_code=400, detail="source_bboxes required for 'refine' mode"
                )
            bboxes = [tuple(b) for b in request.source_bboxes]

        elif request.mode == "manual":
            if request.manual_bbox:
                bboxes = [tuple(request.manual_bbox)]
            elif request.point_coords and request.point_labels:
                output = detector.detect_from_points(
                    image,
                    point_coords=[tuple(c) for c in request.point_coords],
                    point_labels=request.point_labels,
                    include_intermediate_masks=request.include_intermediate_masks,
                )
                results = _format_detection_results(output.detections)
                response: Dict[str, Any] = {
                    "success": True,
                    "mode": request.mode,
                    "detections_count": len(results),
                    "detections": results,
                }
                if request.include_intermediate_masks and output.intermediate_masks:
                    response["intermediate_masks"] = [
                        {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                        for m in output.intermediate_masks
                    ]
                return response
            else:
                raise HTTPException(
                    status_code=400,
                    detail="manual_bbox or (point_coords + point_labels) required for 'manual' mode",
                )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown mode '{request.mode}'. Use 'grounded', 'refine', or 'manual'.",
            )

        if not bboxes:
            return {
                "success": True,
                "mode": request.mode,
                "detections_count": 0,
                "detections": [],
                "message": "No bounding boxes to segment. Check text prompt or source detections.",
            }

        output = detector.detect_from_bboxes(
            image, bboxes, include_intermediate_masks=request.include_intermediate_masks
        )
        results = _format_detection_results(output.detections)

        response: Dict[str, Any] = {
            "success": True,
            "mode": request.mode,
            "detections_count": len(results),
            "detections": results,
        }
        if request.include_intermediate_masks and output.intermediate_masks:
            response["intermediate_masks"] = [
                {"step": m.step, "description": m.description, "image_base64": m.image_base64}
                for m in output.intermediate_masks
            ]

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("SAM detection failed")
        raise HTTPException(status_code=500, detail="AI segmentation processing failed.")


@router.post("/detect/objects")
async def detect_objects(request: ObjectDetectRequest):
    """Run standalone object detection with RF-DETR (without SAM refinement)."""
    try:
        safe_path = _validate_image_path(request.image_path)
        logger.info("Processing %s detection request for %s", request.detector_name, safe_path)

        image = cv2.imread(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        detector = _get_detector(request.detector_name, request.confidence_threshold)

        class_ids = _classes_for_prompt(detector, request.text_prompt)

        results_raw = detector.detect(image, class_ids=class_ids)

        detections = []
        for idx, (x1, y1, x2, y2, conf, cls_id) in enumerate(results_raw):
            w = x2 - x1
            h = y2 - y1
            area = w * h
            if area < request.min_area or area > request.max_area:
                continue

            contour_pts = [
                {"x": x1, "y": y1}, {"x": x2, "y": y1},
                {"x": x2, "y": y2}, {"x": x1, "y": y2},
            ]
            detections.append({
                "object_id": f"obj_{idx}",
                "bounding_box": {"x": x1, "y": y1, "width": w, "height": h},
                "contour_points": contour_pts,
                "inner_contour_points": [],
                "centroid": {"x": round((x1 + x2) / 2, 2), "y": round((y1 + y2) / 2, 2)},
                "area": float(area),
                "confidence": conf,
                "class_id": cls_id,
                "class_name": detector.get_class_name(cls_id),
            })

        return {
            "success": True,
            "model": request.detector_name,
            "detections_count": len(detections),
            "detections": detections,
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Object detection failed")
        raise HTTPException(status_code=500, detail="Object detection processing failed.")


@router.get("/ai/models")
async def list_ai_models():
    """List available AI segmentation models and object detectors."""
    try:
        from analysis.detection.model_factory import AIModelFactory

        models = AIModelFactory.list_models()
        detectors = AIModelFactory.list_detectors()
        return {
            "success": True,
            "models": [
                {"name": name, "encoder": paths[0], "decoder": paths[1]}
                for name, paths in models.items()
            ],
            "detectors": [
                {"name": name, "model": path, "available": os.path.isfile(path)}
                for name, path in detectors.items()
            ],
        }
    except Exception:
        logger.exception("Failed to list AI models")
        raise HTTPException(status_code=500, detail="Failed to list AI models.")


@router.post("/ai/cache/clear")
async def clear_ai_cache():
    """Clear cached AI model instances. Useful after updating model files."""
    _sam_detector_cache.clear()
    _detector_cache.clear()
    logger.info("AI model cache cleared")
    return {"success": True, "message": "Model cache cleared"}


@router.post("/evaluate")
async def evaluate_objects():
    """Evaluate detected objects (color, shape, measurements)."""
    # TODO: Implement object evaluation
    return {"message": "Object evaluation initiated"}


@router.get("/results/{result_id}")
async def get_analysis_results(result_id: str):
    """Get analysis results by ID."""
    # TODO: Implement result retrieval
    return {"result_id": result_id, "data": {}}
