"""
Base detector interface for ROI detection methods.
All detectors extend this ABC to ensure consistent return types and intermediate mask support.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import cv2
import base64


@dataclass
class IntermediateMask:
    """Represents a binary mask at a specific pipeline stage for compliance auditing."""
    step: str
    description: str
    image_base64: str  # PNG encoded as base64 string


def mask_to_base64(mask: np.ndarray) -> str:
    """Convert a numpy array (binary or grayscale) to a base64-encoded PNG string.

    Args:
        mask: Binary mask (uint8, 0/255) or grayscale image.

    Returns:
        Base64-encoded PNG data URI fragment (without 'data:image/png;base64,' prefix).
    """
    if mask.dtype != np.uint8:
        if mask.max() <= 1:
            mask = (mask * 255).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

    success, buffer = cv2.imencode('.png', mask)
    if not success:
        return ''
    return base64.b64encode(buffer.tobytes()).decode('utf-8')


@dataclass
class DetectionResult:
    """Standard result from any detection method."""
    object_id: str
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    contour: np.ndarray
    area: float
    confidence: float
    mask: Optional[np.ndarray] = None
    centroid: Optional[Tuple[float, float]] = None
    inner_contour: Optional[np.ndarray] = None


@dataclass
class DetectionOutput:
    """Complete output from a detection run, including intermediate masks."""
    detections: List[DetectionResult]
    intermediate_masks: List[IntermediateMask] = field(default_factory=list)


def get_contour_centroid(contour: np.ndarray) -> Tuple[float, float]:
    """Get the centroid coordinates of a contour."""
    M = cv2.moments(contour)
    if M['m00'] == 0:
        x, y, w, h = cv2.boundingRect(contour)
        return (x + w / 2, y + h / 2)

    cx = M['m10'] / M['m00']
    cy = M['m01'] / M['m00']
    return (cx, cy)


def shrink_contour(contour: np.ndarray, shrink_factor: float) -> np.ndarray:
    """Shrink contour points toward the centroid of the object.

    Args:
        contour: OpenCV contour array (N, 1, 2) or (N, 2)
        shrink_factor: Factor between 0 and 1 (0 = no change, 1 = all points at center)

    Returns:
        Shrunk contour with same shape as input
    """
    if shrink_factor <= 0 or len(contour) == 0:
        return contour

    M = cv2.moments(contour)
    if M['m00'] == 0:
        return contour

    cx = M['m10'] / M['m00']
    cy = M['m01'] / M['m00']

    shrunk = np.zeros_like(contour)

    for i, point in enumerate(contour):
        x, y = point[0] if len(point.shape) > 1 else point

        new_x = x + (cx - x) * shrink_factor
        new_y = y + (cy - y) * shrink_factor

        shrunk[i][0] = [int(new_x), int(new_y)]

    return shrunk


def shrink_contour_distance(contour: np.ndarray, distance_px: float) -> np.ndarray:
    """Inset a contour by a FIXED distance while preserving its shape.

    This produces an inward offset (parallel curve) of the boundary: every edge
    moves in by ``distance_px`` and the original outline is kept — unlike a
    radial collapse toward the centroid, which would boxify/round irregular
    shapes. It is implemented as morphological erosion of the filled region by
    radius ``distance_px``, then re-extracting the contour.

    Args:
        contour: OpenCV contour array (N, 1, 2) or (N, 2)
        distance_px: Inset distance in pixels (> 0). 0 = no change.

    Returns:
        Shrunk contour with the same (N, 1, 2) shape as input. If the inset is
        so large that the region fully erodes away, a single centroid point is
        returned (matching full percentage shrink).
    """
    if distance_px <= 0 or len(contour) == 0:
        return contour

    M = cv2.moments(contour)
    if M['m00'] == 0:
        return contour

    cx = M['m10'] / M['m00']
    cy = M['m01'] / M['m00']

    pts = np.asarray(contour).reshape(-1, 2)
    x_min, y_min = int(pts[:, 0].min()), int(pts[:, 1].min())
    x_max, y_max = int(pts[:, 0].max()), int(pts[:, 1].max())

    # Pad so the real boundary (not the canvas edge) is what gets eroded.
    pad = int(np.ceil(distance_px)) + 1
    w = (x_max - x_min) + 2 * pad
    h = (y_max - y_min) + 2 * pad
    if w <= 0 or h <= 0:
        return contour

    mask = np.zeros((h, w), dtype=np.uint8)
    local_pts = pts - np.array([x_min - pad, y_min - pad], dtype=pts.dtype)
    cv2.fillPoly(mask, [local_pts.astype(np.int32)], 1)

    radius = int(round(distance_px))
    if radius < 1:
        return contour
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    eroded = cv2.erode(mask, kernel)

    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.array([[[int(cx), int(cy)]]], dtype=np.int32)

    best = max(contours, key=cv2.contourArea)
    shifted = best + np.array([[x_min - pad, y_min - pad]], dtype=best.dtype)
    return shifted.astype(np.int32).reshape(-1, 1, 2)


def apply_shrink(
    contour: np.ndarray,
    shrink_mode: str,
    shrink_factor: float,
    shrink_distance_px: float,
) -> np.ndarray:
    """Dispatch ROI inset by mode: 'distance' (fixed px) or 'percent' (factor)."""
    if shrink_mode == "distance" and shrink_distance_px > 0:
        return shrink_contour_distance(contour, shrink_distance_px)
    return shrink_contour(contour, shrink_factor)


class BaseDetector(ABC):
    """Abstract base class for all ROI detection methods."""

    @abstractmethod
    def detect(self, image: np.ndarray, include_intermediate_masks: bool = False) -> DetectionOutput:
        """Detect objects in the given image.

        Args:
            image: Input image (BGR format for OpenCV).
            include_intermediate_masks: If True, capture and return intermediate masks at each pipeline stage.

        Returns:
            DetectionOutput containing detections and optionally intermediate masks.
        """
        ...
