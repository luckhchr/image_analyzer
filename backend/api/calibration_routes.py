"""
Calibration API Routes - ColorChecker calibration and LUT management.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, HTTPException, Request
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field
import cv2
import numpy as np

from auth import get_current_user_from_cookies, is_admin

router = APIRouter()
logger = logging.getLogger(__name__)


# --- Pydantic request models ---

class GridPoint(BaseModel):
    row: int
    col: int
    x: float
    y: float


class SamplePatchesRequest(BaseModel):
    image_path: str
    checker_id: str
    grid_points: List[GridPoint] = []
    patch_size_mm: Optional[float] = None
    rgb_tolerance: float = 0.05
    sampling_diameter_mm: Optional[float] = None


class AutoAlignRequest(BaseModel):
    images: List[str]
    target_types: List[str]


class MultiTarget(BaseModel):
    checker_id: str
    image_path: str
    grid_points: List[GridPoint] = []
    patch_size_mm: Optional[float] = None


class SampleMultiRequest(BaseModel):
    targets: List[MultiTarget]
    rgb_tolerance: float = 0.05
    sampling_diameter_mm: Optional[float] = None


class BuildLutRequest(BaseModel):
    measured_labs: List[List[float]] = []
    reference_labs: List[List[float]] = []
    patch_names: Optional[List[str]] = None
    resolution: int = 16
    pixels_per_mm: float = 0.0
    patch_size_mm: float = 0.0


class ApplyLutRequest(BaseModel):
    lut_data: Dict[str, Any] = Field(..., description="3D LUT structure")
    segment_labs: List[List[float]] = []


class SaveLutRequest(BaseModel):
    lut_data: Dict[str, Any] = Field(..., description="3D LUT structure")
    colorchecker_type: str = ""
    user_name: str = ""
    patch_count: int = 0
    mean_delta_e00: float = 0.0
    pixels_per_mm: float = 0.0
    patch_size_mm: float = 0.0
    base_image_width: int = 0
    base_image_height: int = 0
    calibration_image_path: str = ""


class CheckerPatch(BaseModel):
    row: int
    col: int
    name: str = ""
    lab: List[float] = Field(..., description="Reference [L, a, b] value")


class SaveCheckerRequest(BaseModel):
    id: str = ""
    name: str
    description: str = ""
    rows: int
    cols: int
    patch_size_mm: float = 51
    sampling_diameter_mm: float = 10
    patches: List[CheckerPatch]


class DraftAlignRequest(BaseModel):
    image_path: str
    rows: int
    cols: int


class DraftSampleRequest(BaseModel):
    image_path: str
    grid_points: List[GridPoint]
    sampling_diameter_mm: float = 10
    patch_size_mm: float = 0.0  # 0 = unknown (skip px/mm)


def _slugify_id(value: str) -> str:
    """Turn a free-form string into a safe checker id (alnum + underscore)."""
    import re
    s = re.sub(r'[^a-z0-9]+', '_', (value or '').strip().lower()).strip('_')
    return s


def _validate_image_path(image_path: str) -> str:
    """Validate that image_path is within the allowed upload directory."""
    from common.security import AllowedPathValidator, get_uploads_dir

    validator = AllowedPathValidator(get_uploads_dir())
    resolved = validator.validate(image_path)
    return str(resolved)


# --- Routes ---


@router.get("/colorchecker/types")
async def list_colorchecker_types():
    """List available colorchecker definition types."""
    try:
        from calibration.colorchecker_calibrator import ColorCheckerLoader

        types = ColorCheckerLoader.list_types()
        return {"success": True, "types": types}
    except Exception as e:
        logger.exception("Failed to list colorchecker types")
        raise HTTPException(status_code=500, detail="Failed to list colorchecker types.")


@router.get("/colorchecker/types/{checker_id}")
async def get_colorchecker(checker_id: str):
    """Get colorchecker definition by ID."""
    try:
        from calibration.colorchecker_calibrator import ColorCheckerLoader

        data = ColorCheckerLoader.load(checker_id)
        if not data:
            raise HTTPException(
                status_code=404, detail=f"Colorchecker '{checker_id}' not found"
            )
        return {"success": True, "checker": data}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to get colorchecker '%s'", checker_id)
        raise HTTPException(status_code=500, detail="Failed to load colorchecker definition.")


@router.post("/colorchecker/types")
async def save_checker(request: SaveCheckerRequest):
    """Create or update a calibration target definition."""
    try:
        from calibration.colorchecker_calibrator import ColorCheckerLoader
        from common.security import sanitize_filename_id

        raw_id = _slugify_id(request.id or request.name)
        if not raw_id:
            raise HTTPException(status_code=400, detail="Target id or name is required.")
        safe_id = sanitize_filename_id(raw_id)
        if ColorCheckerLoader.is_builtin(safe_id):
            raise HTTPException(status_code=400, detail="Cannot overwrite a built-in target.")

        checker = {
            "id": safe_id,
            "name": request.name,
            "description": request.description,
            "rows": request.rows,
            "cols": request.cols,
            "patch_size_mm": request.patch_size_mm,
            "sampling_diameter_mm": request.sampling_diameter_mm,
            "patches": [
                {
                    "id": i + 1,
                    "row": p.row,
                    "col": p.col,
                    "name": p.name,
                    "lab": [round(float(v), 2) for v in p.lab],
                }
                for i, p in enumerate(request.patches)
            ],
        }
        full = ColorCheckerLoader.save(checker)
        return {"success": True, "checker": full}
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Failed to save calibration target")
        raise HTTPException(status_code=500, detail="Failed to save calibration target.")


@router.delete("/colorchecker/types/{checker_id}")
async def delete_checker(checker_id: str):
    """Delete a custom calibration target (built-ins are protected)."""
    try:
        from calibration.colorchecker_calibrator import ColorCheckerLoader
        from common.security import sanitize_filename_id

        safe_id = sanitize_filename_id(checker_id)
        if ColorCheckerLoader.is_builtin(safe_id):
            raise HTTPException(status_code=400, detail="Built-in targets cannot be deleted.")
        if not ColorCheckerLoader.delete(safe_id):
            raise HTTPException(status_code=404, detail="Target not found.")
        return {"success": True, "message": f"Target '{safe_id}' deleted"}
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid target id.")
    except Exception:
        logger.exception("Failed to delete target '%s'", checker_id)
        raise HTTPException(status_code=500, detail="Failed to delete target.")


@router.post("/colorchecker/draft/align")
def draft_align(request: DraftAlignRequest):
    """Auto-align a generic rows x cols grid to a reference image (no checker needed)."""
    try:
        from calibration.auto_align import align_generic_grid

        if not (1 <= request.rows <= 30 and 1 <= request.cols <= 30):
            raise HTTPException(status_code=400, detail="rows and cols must be between 1 and 30.")
        safe_path = _validate_image_path(request.image_path)
        result = align_generic_grid(safe_path, request.rows, request.cols)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Alignment failed."))
        return result
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image path.")
    except Exception:
        logger.exception("Draft alignment failed")
        raise HTTPException(status_code=500, detail="Draft alignment failed. Please try again.")


@router.post("/colorchecker/draft/sample")
def draft_sample(request: DraftSampleRequest):
    """Sample measured LAB values at the given grid points (no reference needed)."""
    try:
        from calibration.colorchecker_calibrator import (
            compute_pixels_per_mm,
            sample_patch_circular,
        )
        from calibration.auto_align import _load_image

        safe_path = _validate_image_path(request.image_path)
        image = _load_image(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")
        if not request.grid_points:
            raise HTTPException(status_code=400, detail="No grid points provided.")

        sorted_points = sorted(request.grid_points, key=lambda g: (g.row, g.col))

        cell_size = _median_cell_size(sorted_points)
        extents = _measure_extents_parallel(image, sorted_points, 0.05, cell_size)
        patch_measurements = []
        for gp, extent in zip(sorted_points, extents):
            extent["row"] = gp.row
            extent["col"] = gp.col
            patch_measurements.append(extent)

        ppm = 0.0
        if request.patch_size_mm > 0:
            ppm = compute_pixels_per_mm(patch_measurements, request.patch_size_mm)["pixels_per_mm"]

        fallback_radius = (request.sampling_diameter_mm * ppm) / 2 if ppm > 0 else (0.35 * cell_size if cell_size > 0 else 0.0)
        radius_px = _patch_sample_radius(patch_measurements, cell_size, fallback_radius)

        patches = []
        for gp in sorted_points:
            lab = sample_patch_circular(image, int(gp.x), int(gp.y), radius_px)
            patches.append({
                "row": gp.row,
                "col": gp.col,
                "lab": [round(float(v), 2) for v in lab],
            })
        return {
            "success": True,
            "pixels_per_mm": round(ppm, 4),
            "radius_px": radius_px,
            "patches": patches,
        }
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image path.")
    except Exception:
        logger.exception("Draft sampling failed")
        raise HTTPException(status_code=500, detail="Failed to sample patches. Please try again.")


@router.post("/auto-align")
def auto_align(request: AutoAlignRequest):
    """Detect the selected color charts in the given photos and return aligned patch centers."""
    try:
        from calibration.auto_align import auto_align_images

        if not request.images:
            raise HTTPException(status_code=400, detail="No images provided.")
        if not request.target_types:
            raise HTTPException(status_code=400, detail="No target types provided.")

        for p in request.images:
            _validate_image_path(p)

        result = auto_align_images(request.images, request.target_types)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Auto-align failed."))
        return result

    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image path.")
    except Exception as e:
        logger.exception("Auto-align failed")
        raise HTTPException(status_code=500, detail="Auto-alignment failed. Please try again.")


@router.post("/colorchecker/sample")
def sample_patches(request: SamplePatchesRequest):
    """Sample patch colors from an image."""
    try:
        from calibration.colorchecker_calibrator import (
            sample_patch_circular,
            compute_patch_report,
            compute_pixels_per_mm,
            ColorCheckerLoader,
        )

        # Validate path
        safe_path = _validate_image_path(request.image_path)

        checker = ColorCheckerLoader.load(request.checker_id)
        if not checker:
            raise HTTPException(
                status_code=404,
                detail=f"Colorchecker '{request.checker_id}' not found",
            )

        from calibration.auto_align import _load_image

        image = _load_image(safe_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image")

        patch_size_mm = (
            request.patch_size_mm
            if request.patch_size_mm is not None
            else checker.get("patch_size_mm", 51)
        )
        sampling_diameter_mm = (
            request.sampling_diameter_mm
            if request.sampling_diameter_mm is not None
            else checker.get("sampling_diameter_mm", 10)
        )

        # Sort grid points by (row, col) to match patch order
        sorted_points = sorted(request.grid_points, key=lambda g: (g.row, g.col))

        # Build patch lookup: (row, col) -> reference
        patch_map = {}
        for p in checker.get("patches", []):
            patch_map[(p["row"], p["col"])] = p

        # Measure each patch extent via flood fill (parallel across patches)
        cell_size = _median_cell_size(sorted_points)
        extents = _measure_extents_parallel(
            image, sorted_points, request.rgb_tolerance, cell_size
        )
        patch_measurements = []
        for gp, extent in zip(sorted_points, extents):
            extent["row"] = gp.row
            extent["col"] = gp.col
            patch_measurements.append(extent)

        # Compute conversion factor
        ppm_info = compute_pixels_per_mm(patch_measurements, patch_size_mm)
        pixels_per_mm = ppm_info["pixels_per_mm"]

        # Fallback: estimate from grid spacing if flood fill failed
        if pixels_per_mm <= 0:
            rows: Dict[int, List[float]] = {}
            for gp in sorted_points:
                r = gp.row
                rows.setdefault(r, []).append(gp.x)
            avg_cell_width_px = 0
            n_cells = 0
            for r, xs in rows.items():
                if len(xs) > 1:
                    diffs = [abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
                    avg_cell_width_px += sum(diffs) / len(diffs)
                    n_cells += len(diffs)
            if n_cells > 0:
                avg_cell_width_px /= n_cells
                pixels_per_mm = (
                    avg_cell_width_px / patch_size_mm if patch_size_mm > 0 else 1.0
                )

        radius_px = _patch_sample_radius(
            patch_measurements,
            cell_size,
            (sampling_diameter_mm * pixels_per_mm) / 2,
        )

        # Sample patch colors
        measured_labs = []
        reference_labs = []
        patch_names = []

        for gp in sorted_points:
            r, c = gp.row, gp.col
            px, py = int(gp.x), int(gp.y)

            lab = sample_patch_circular(image, px, py, radius_px)
            measured_labs.append(lab)

            if (r, c) in patch_map:
                patch = patch_map[(r, c)]
                reference_labs.append(tuple(patch["lab"]))
                patch_names.append(patch["name"])
            else:
                reference_labs.append((0, 0, 0))
                patch_names.append(f"Row {r} Col {c}")

        # Compute report
        report, summary = compute_patch_report(
            measured_labs, reference_labs, patch_names
        )

        return {
            "success": True,
            "checker_id": request.checker_id,
            "n_patches": len(measured_labs),
            "radius_px": radius_px,
            "patch_size_mm": patch_size_mm,
            "pixels_per_mm": round(pixels_per_mm, 4),
            "pixels_per_mm_std": ppm_info["pixels_per_mm_std"],
            "per_patch_ppm": ppm_info["per_patch_ppm"],
            "outlier_patches": ppm_info["outlier_patches"],
            "mean_rotation_angle": ppm_info["mean_rotation_angle"],
            "rotation_std": ppm_info["rotation_std"],
            "patch_measurements": patch_measurements,
            "measured_labs": [list(l) for l in measured_labs],
            "reference_labs": [list(l) for l in reference_labs],
            "patch_names": patch_names,
            "report": report,
            "summary": summary,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Patch sampling failed")
        raise HTTPException(
            status_code=500, detail="Failed to sample patches. Please try again."
        )


def _median_cell_size(points: List[GridPoint]) -> float:
    xs_by_row: Dict[int, List[float]] = {}
    ys_by_col: Dict[int, List[float]] = {}
    for p in points:
        xs_by_row.setdefault(p.row, []).append(p.x)
        ys_by_col.setdefault(p.col, []).append(p.y)
    dists: List[float] = []
    for xs in xs_by_row.values():
        xs.sort()
        dists.extend(abs(b - a) for a, b in zip(xs, xs[1:]))
    for ys in ys_by_col.values():
        ys.sort()
        dists.extend(abs(b - a) for a, b in zip(ys, ys[1:]))
    if not dists:
        return 0.0
    dists.sort()
    return dists[len(dists) // 2]


def _patch_sample_radius(
    patch_measurements: List[Dict[str, Any]],
    cell_size: float,
    fallback_radius: float,
) -> int:
    """Sampling radius that stays inside the measured patch extents.

    Capped by the median inscribed-circle radius of the flood-filled patch
    rectangles (75% of half the smallest minAreaRect dimension), by the
    grid cell size, and by the caller-provided fallback (e.g. the physical
    sampling diameter).  Without extent data the fallback is used.
    """
    caps: List[float] = [float(fallback_radius)]
    if cell_size > 0:
        caps.append(0.35 * cell_size)
    inradii: List[float] = []
    for m in patch_measurements:
        rect = m.get("min_area_rect") or {}
        w = float(rect.get("width") or 0)
        h = float(rect.get("height") or 0)
        if m.get("area_px", 0) > 0 and w > 0 and h > 0:
            inradii.append(0.75 * min(w, h) * 0.5)
    if inradii:
        caps.append(float(np.median(inradii)))
    return max(1, int(min(caps)))


def _measure_extents_parallel(
    image: np.ndarray,
    points: List[GridPoint],
    rgb_tolerance: float,
    cell_size: float,
) -> List[Dict[str, Any]]:
    """Measure patch extents for all grid points, in order.

    Each ``measure_patch_extent`` call is independent and its heavy work (NumPy
    / OpenCV) releases the GIL, so the points are processed on a small thread
    pool to use more than one core within a single request. A local crop bound
    derived from the grid spacing is passed so the work stays local to each
    patch.
    """
    from calibration.colorchecker_calibrator import measure_patch_extent

    max_extent = max(200, int(1.5 * cell_size))
    pts = [(int(gp.x), int(gp.y)) for gp in points]
    if len(pts) <= 1:
        return [measure_patch_extent(image, px, py, rgb_tolerance, max_extent)
                for px, py in pts]
    workers = min(4, os.cpu_count() or 1, len(pts))

    def _one(p: Tuple[int, int]) -> Dict[str, Any]:
        return measure_patch_extent(image, p[0], p[1], rgb_tolerance, max_extent)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, pts))


@router.post("/colorchecker/sample-multi")
def sample_multi(request: SampleMultiRequest):
    """Sample patch colors for several calibration targets (images/charts)."""
    try:
        from calibration.colorchecker_calibrator import (
            sample_patch_circular,
            compute_patch_report,
            compute_pixels_per_mm,
            ColorCheckerLoader,
        )

        if not request.targets:
            raise HTTPException(status_code=400, detail="No targets provided.")

        image_cache: Dict[str, Any] = {}

        from calibration.auto_align import _load_image

        def load_image(path: str) -> Any:
            if path not in image_cache:
                safe = _validate_image_path(path)
                img = _load_image(safe)
                if img is None:
                    raise HTTPException(status_code=400, detail=f"Failed to load image: {path}")
                image_cache[path] = img
            return image_cache[path]

        target_results: List[Dict[str, Any]] = []
        combined_measured: List[Tuple[float, float, float]] = []
        combined_reference: List[Tuple[float, float, float]] = []
        combined_names: List[str] = []
        pooled_ppm: List[float] = []
        any_mm = False

        for tgt in request.targets:
            checker = ColorCheckerLoader.load(tgt.checker_id)
            if not checker:
                raise HTTPException(
                    status_code=404,
                    detail=f"Colorchecker '{tgt.checker_id}' not found",
                )
            image = load_image(tgt.image_path)

            patch_size_mm = (
                tgt.patch_size_mm
                if tgt.patch_size_mm is not None
                else checker.get("patch_size_mm")
            )
            sampling_diameter_mm = (
                request.sampling_diameter_mm
                if request.sampling_diameter_mm is not None
                else checker.get("sampling_diameter_mm", 10)
            )

            sorted_points = sorted(tgt.grid_points, key=lambda g: (g.row, g.col))
            if not sorted_points:
                raise HTTPException(
                    status_code=400,
                    detail=f"No grid points for target '{tgt.checker_id}'.",
                )

            patch_map = {(p["row"], p["col"]): p for p in checker.get("patches", [])}

            cell_size = _median_cell_size(sorted_points)
            extents = _measure_extents_parallel(
                image, sorted_points, request.rgb_tolerance, cell_size
            )
            patch_measurements = []
            for gp, extent in zip(sorted_points, extents):
                extent["row"] = gp.row
                extent["col"] = gp.col
                patch_measurements.append(extent)

            target_ppm = 0.0
            ppm_info: Dict[str, Any] = {
                "per_patch_ppm": [0.0] * len(sorted_points),
                "outlier_patches": [],
                "mean_rotation_angle": 0.0,
                "rotation_std": 0.0,
            }
            if patch_size_mm:
                ppm_info = compute_pixels_per_mm(patch_measurements, patch_size_mm)
                target_ppm = ppm_info["pixels_per_mm"]
                if target_ppm > 0:
                    any_mm = True
                    pooled_ppm.extend(
                        v for v in ppm_info["per_patch_ppm"] if v > 0
                    )

            if target_ppm > 0:
                fallback_radius = (sampling_diameter_mm * target_ppm) / 2
            elif cell_size > 0:
                fallback_radius = 0.35 * cell_size
            else:
                fallback_radius = 0.01 * max(image.shape[:2])
            radius_px = _patch_sample_radius(
                patch_measurements, cell_size, fallback_radius
            )

            measured: List[Tuple[float, float, float]] = []
            reference: List[Tuple[float, float, float]] = []
            names: List[str] = []
            for gp in sorted_points:
                lab = sample_patch_circular(image, int(gp.x), int(gp.y), radius_px)
                measured.append(lab)
                patch = patch_map.get((gp.row, gp.col))
                if patch:
                    reference.append(tuple(patch["lab"]))
                    names.append(patch["name"])
                else:
                    reference.append((0.0, 0.0, 0.0))
                    names.append(f"Row {gp.row} Col {gp.col}")

            report, summary = compute_patch_report(measured, reference, names)
            target_results.append(
                {
                    "checker_id": tgt.checker_id,
                    "image_path": tgt.image_path,
                    "patch_size_mm": patch_size_mm,
                    "pixels_per_mm": round(target_ppm, 4),
                    "radius_px": radius_px,
                    "n_patches": len(measured),
                    "patch_measurements": patch_measurements,
                    "outlier_patches": ppm_info.get("outlier_patches", []),
                    "per_patch_ppm": ppm_info["per_patch_ppm"],
                    "mean_rotation_angle": ppm_info.get("mean_rotation_angle", 0.0),
                    "rotation_std": ppm_info.get("rotation_std", 0.0),
                    "measured_labs": [list(l) for l in measured],
                    "reference_labs": [list(l) for l in reference],
                    "patch_names": names,
                    "report": report,
                    "summary": summary,
                }
            )
            combined_measured.extend(measured)
            combined_reference.extend(reference)
            combined_names.extend(names)

        if pooled_ppm:
            mean_ppm = sum(pooled_ppm) / len(pooled_ppm)
            var = sum((v - mean_ppm) ** 2 for v in pooled_ppm) / len(pooled_ppm)
            combined_ppm = mean_ppm
            combined_ppm_std = var ** 0.5
        else:
            combined_ppm = 0.0
            combined_ppm_std = 0.0

        combined_report, combined_summary = compute_patch_report(
            combined_measured, combined_reference, combined_names
        )

        return {
            "success": True,
            "targets": target_results,
            "pixels_per_mm": round(combined_ppm, 4),
            "pixels_per_mm_std": round(combined_ppm_std, 4),
            "mm_reference_available": any_mm,
            "measured_labs": [list(l) for l in combined_measured],
            "reference_labs": [list(l) for l in combined_reference],
            "patch_names": combined_names,
            "report": combined_report,
            "summary": combined_summary,
        }

    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image path.")
    except Exception as e:
        logger.exception("Multi-target patch sampling failed")
        raise HTTPException(
            status_code=500, detail="Failed to sample patches. Please try again."
        )


@router.post("/colorchecker/build-lut")
def build_lut(request: BuildLutRequest):
    """Build a 3D LUT from measured vs reference LAB values."""
    try:
        from calibration.colorchecker_calibrator import (
            build_lut_16c,
            apply_lut,
            compute_patch_report,
        )

        patch_names = request.patch_names or []
        measured = [tuple(l) for l in request.measured_labs]
        reference = [tuple(l) for l in request.reference_labs]

        if len(measured) != len(reference):
            raise HTTPException(
                status_code=400,
                detail="measured_labs and reference_labs must have same length",
            )

        if len(measured) < 3:
            raise HTTPException(
                status_code=400,
                detail="Need at least 3 patch pairs to build LUT",
            )

        lut_data = build_lut_16c(measured, reference, request.resolution)
        corrected_labs = [apply_lut(m, lut_data) for m in measured]
        post_report, post_summary = compute_patch_report(
            corrected_labs, reference, patch_names
        )

        return {
            "success": True,
            "lut_data": lut_data,
            "pixels_per_mm": (
                round(request.pixels_per_mm, 4) if request.pixels_per_mm else 0
            ),
            "patch_size_mm": request.patch_size_mm,
            "corrected_labs": [list(l) for l in corrected_labs],
            "post_report": post_report,
            "post_summary": post_summary,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("LUT build failed")
        raise HTTPException(
            status_code=500, detail="Failed to build LUT. Please try again."
        )


@router.post("/colorchecker/apply-lut")
def apply_lut_to_segments(request: ApplyLutRequest):
    """Apply a LUT to segment LAB values."""
    try:
        from calibration.colorchecker_calibrator import apply_lut

        corrected = [apply_lut(tuple(lab), request.lut_data) for lab in request.segment_labs]

        return {
            "success": True,
            "corrected_labs": [list(l) for l in corrected],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("LUT application failed")
        raise HTTPException(
            status_code=500, detail="Failed to apply LUT. Please try again."
        )


# ---- LUT Management ----


@router.get("/luts")
async def list_luts():
    """List saved LUT profiles."""
    try:
        from calibration.lut_manager import get_lut_manager

        mgr = get_lut_manager()
        luts = mgr.list_luts()
        return {"success": True, "luts": luts}
    except Exception as e:
        logger.exception("Failed to list LUTs")
        raise HTTPException(status_code=500, detail="Failed to list LUT profiles.")


@router.get("/luts/{lut_id}")
async def get_lut(lut_id: str):
    """Get a saved LUT profile by ID."""
    try:
        from calibration.lut_manager import get_lut_manager

        mgr = get_lut_manager()
        data = mgr.load_lut(lut_id)
        if not data:
            raise HTTPException(
                status_code=404, detail=f"LUT '{lut_id}' not found"
            )
        return {"success": True, "lut": data}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to get LUT '%s'", lut_id)
        raise HTTPException(status_code=500, detail="Failed to load LUT profile.")


@router.post("/luts/save")
async def save_lut(request: SaveLutRequest):
    """Save a LUT profile."""
    try:
        from calibration.lut_manager import get_lut_manager

        # Validate the optional calibration chart image path (uploads dir only).
        chart_path = ""
        if request.calibration_image_path:
            try:
                chart_path = _validate_image_path(request.calibration_image_path)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="calibration_image_path is not an accessible upload.",
                )

        mgr = get_lut_manager()
        lut_id = mgr.save_lut(
            request.lut_data,
            request.colorchecker_type,
            request.user_name,
            request.patch_count,
            request.mean_delta_e00,
            request.pixels_per_mm,
            request.patch_size_mm,
            request.base_image_width,
            request.base_image_height,
            chart_path,
        )

        if not lut_id:
            raise HTTPException(status_code=500, detail="Failed to save LUT")

        return {"success": True, "lut_id": lut_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to save LUT")
        raise HTTPException(
            status_code=500, detail="Failed to save LUT profile. Please try again."
        )


@router.delete("/luts/{lut_id}")
async def delete_lut(lut_id: str, request: Request):
    """Delete a saved LUT profile (admin only)."""
    current_user = get_current_user_from_cookies(dict(request.cookies))
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    if not is_admin(current_user):
        raise HTTPException(status_code=403, detail="Admin privileges required to delete LUTs")
    try:
        from calibration.lut_manager import get_lut_manager

        mgr = get_lut_manager()
        success = mgr.delete_lut(lut_id)
        if not success:
            raise HTTPException(status_code=404, detail="LUT not found")
        return {"success": True, "message": f"LUT '{lut_id}' deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to delete LUT '%s'", lut_id)
        raise HTTPException(status_code=500, detail="Failed to delete LUT profile.")
