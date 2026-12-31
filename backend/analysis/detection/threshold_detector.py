"""
Threshold-based Object Detection
Implements RGB, HSL, and LAB thresholding for object segmentation.
Extends BaseDetector for consistent interface with other detection methods.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np
import cv2
from enum import Enum

from .base_detector import (
    BaseDetector,
    DetectionResult,
    DetectionOutput,
    IntermediateMask,
    mask_to_base64,
    get_contour_centroid,
    shrink_contour,
    apply_shrink,
)


def hsl_to_hsv(h: float, s: float, l: float) -> Tuple[float, float, float]:
    """Convert HSL (0-360, 0-100, 0-100) to HSV (0-360, 0-100, 0-100)."""
    s_norm = s / 100.0
    l_norm = l / 100.0

    if s_norm == 0:
        hsv_s = 0
    else:
        hsv_s = (s_norm * min(l_norm, 1 - l_norm)) / (l_norm + s_norm * (1 - l_norm) if l_norm <= 0.5 else l_norm + s_norm * (l_norm - 1))

    v = l_norm + s_norm * min(l_norm, 1 - l_norm)

    return (h, hsv_s * 100, v * 100)


def hsl_to_opencv_hsv(h: float, s: float, l: float) -> Tuple[int, int, int]:
    """Convert HSL (0-360, 0-100, 0-100) to OpenCV HSV (0-180, 0-255, 0-255)."""
    h_norm = h / 2.0
    s_norm = int((s / 100.0) * 255)
    l_norm = int((l / 100.0) * 255)

    return (int(h_norm), s_norm, l_norm)


class ColorSpace(Enum):
    """Color space options for thresholding."""
    RGB = "rgb"
    HSV = "hsv"
    LAB = "lab"
    GRAY = "gray"
    LCH = "lch"


@dataclass
class ThresholdRange:
    """Defines a threshold range for color segmentation."""
    lower: Tuple[int, int, int]
    upper: Tuple[int, int, int]

    @classmethod
    def from_dict(cls, data: dict) -> 'ThresholdRange':
        return cls(
            lower=tuple(data['lower']),
            upper=tuple(data['upper'])
        )


class ThresholdDetector(BaseDetector):
    """Threshold-based object detector supporting multiple color spaces."""

    def __init__(self):
        self._threshold_ranges: List[ThresholdRange] = []
        self._color_space: ColorSpace = ColorSpace.HSV
        self._min_area: float = 100.0
        self._max_area: float = float('inf')
        self._morphology_opening: bool = True
        self._morphology_kernel_size: int = 3
        self._shrink_factor: float = 0.0
        self._inverse_shrink: bool = False
        self._shrink_mode: str = "percent"
        self._shrink_distance_px: float = 0.0

    def set_shrink_factor(self, shrink_factor: float):
        """Set ROI shrinking factor (0-1)."""
        self._shrink_factor = max(0.0, min(1.0, shrink_factor))

    def set_shrink_mode(self, shrink_mode: str):
        """ROI shrink mode: 'percent' (factor toward centroid) or 'distance' (fixed px inset)."""
        self._shrink_mode = shrink_mode if shrink_mode in ("percent", "distance") else "percent"

    def set_shrink_distance_px(self, distance_px: float):
        """Fixed inset distance in pixels for 'distance' mode (0 = disabled)."""
        self._shrink_distance_px = max(0.0, float(distance_px))

    def _apply_shrink(self, contour):
        """Inset a contour per the configured shrink mode."""
        return apply_shrink(contour, self._shrink_mode, self._shrink_factor, self._shrink_distance_px)

    def set_inverse_shrink(self, inverse: bool):
        """Set inverse shrink mode. When True, keeps outer ring instead of center."""
        self._inverse_shrink = inverse

    def set_color_space(self, color_space: ColorSpace):
        """Set the color space for thresholding."""
        self._color_space = color_space

    def set_threshold_range(self, lower: Tuple[int, int, int], upper: Tuple[int, int, int]):
        """Set threshold range for segmentation."""
        self._threshold_ranges = [ThresholdRange(lower=lower, upper=upper)]

    def add_threshold_range(self, lower: Tuple[int, int, int], upper: Tuple[int, int, int]):
        """Add multiple threshold ranges for complex segmentation."""
        self._threshold_ranges.append(ThresholdRange(lower=lower, upper=upper))

    def set_area_filter(self, min_area: float, max_area: float):
        """Filter detected objects by area."""
        self._min_area = min_area
        self._max_area = max_area

    def detect(self, image: np.ndarray, include_intermediate_masks: bool = False) -> DetectionOutput:
        if len(self._threshold_ranges) == 0:
            raise ValueError("No threshold ranges defined")

        intermediate_masks: List[IntermediateMask] = []

        # Convert to appropriate color space
        converted = self._convert_color_space(image, self._color_space)

        # Apply thresholding
        masks = []
        for threshold_range in self._threshold_ranges:
            mask = self._apply_threshold(converted, threshold_range)
            masks.append(mask)

        # Combine masks (OR operation)
        combined_mask = np.zeros_like(masks[0])
        for mask in masks:
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        if include_intermediate_masks:
            intermediate_masks.append(IntermediateMask(
                step="color_threshold",
                description=f"Color threshold in {self._color_space.value.upper()} space ({len(self._threshold_ranges)} range(s))",
                image_base64=mask_to_base64(combined_mask),
            ))

        # Apply morphological operations to clean up noise
        if self._morphology_opening:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self._morphology_kernel_size, self._morphology_kernel_size)
            )
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        if include_intermediate_masks:
            intermediate_masks.append(IntermediateMask(
                step="after_morphology",
                description=f"Morph open+close (kernel={self._morphology_kernel_size})",
                image_base64=mask_to_base64(combined_mask),
            ))

        # Find contours
        contours, _ = cv2.findContours(
            combined_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Extract detection results
        detections: List[DetectionResult] = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)

            if area < self._min_area or area > self._max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            centroid = get_contour_centroid(contour)
            shrunk_contour = self._apply_shrink(contour)

            result_contour = shrunk_contour if not self._inverse_shrink else contour
            inner_contour = shrunk_contour if self._inverse_shrink else None

            confidence = min(1.0, area / 10000.0)

            detection = DetectionResult(
                object_id=f"obj_{idx}",
                bounding_box=(x, y, w, h),
                contour=result_contour,
                area=area,
                confidence=confidence,
                centroid=centroid,
                inner_contour=inner_contour
            )
            detections.append(detection)

        detections.sort(key=lambda d: d.confidence, reverse=True)

        return DetectionOutput(
            detections=detections,
            intermediate_masks=intermediate_masks if include_intermediate_masks else [],
        )

    def _convert_color_space(self, image: np.ndarray, color_space: ColorSpace) -> np.ndarray:
        """Convert image to specified color space."""
        if color_space == ColorSpace.RGB:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif color_space == ColorSpace.HSV:
            return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        elif color_space == ColorSpace.LAB:
            return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        elif color_space == ColorSpace.GRAY:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif color_space == ColorSpace.LCH:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            l_ch = np.zeros_like(lab, dtype=np.uint8)
            l_ch[:, :, 0] = (lab[:, :, 0] * 2.55).astype(np.uint8)
            a_ch = lab[:, :, 1].astype(np.float32) - 128
            b_ch = lab[:, :, 2].astype(np.float32) - 128
            c_star = np.sqrt(a_ch * a_ch + b_ch * b_ch)
            l_ch[:, :, 1] = np.clip(c_star * (255.0 / 150.0), 0, 255).astype(np.uint8)
            hue_deg = np.degrees(np.arctan2(b_ch, a_ch)) % 360.0
            l_ch[:, :, 2] = (hue_deg * (255.0 / 360.0)).astype(np.uint8)
            return l_ch
        else:
            return image

    def _apply_threshold(self, image: np.ndarray, threshold_range: ThresholdRange) -> np.ndarray:
        """Apply threshold to image."""
        if self._color_space == ColorSpace.GRAY:
            mask = cv2.inRange(
                image,
                threshold_range.lower[0],
                threshold_range.upper[0]
            )
        else:
            mask = cv2.inRange(
                image,
                np.array(threshold_range.lower),
                np.array(threshold_range.upper)
            )

        return mask

    @staticmethod
    def create_preset_red_detection() -> 'ThresholdDetector':
        """Create detector preset for red objects in HSV."""
        detector = ThresholdDetector()
        detector.set_color_space(ColorSpace.HSV)
        detector.set_threshold_range(
            lower=(0, 100, 100),
            upper=(15, 255, 255)
        )
        detector.add_threshold_range(
            lower=(160, 100, 100),
            upper=(180, 255, 255)
        )
        return detector

    @staticmethod
    def create_preset_blue_detection() -> 'ThresholdDetector':
        """Create detector preset for blue objects in HSV."""
        detector = ThresholdDetector()
        detector.set_color_space(ColorSpace.HSV)
        detector.set_threshold_range(
            lower=(100, 100, 100),
            upper=(130, 255, 255)
        )
        return detector

    @staticmethod
    def create_preset_green_detection() -> 'ThresholdDetector':
        """Create detector preset for green objects in HSV."""
        detector = ThresholdDetector()
        detector.set_color_space(ColorSpace.HSV)
        detector.set_threshold_range(
            lower=(40, 100, 100),
            upper=(80, 255, 255)
        )
        return detector


def apply_simple_threshold(image: np.ndarray, threshold_value: int = 127) -> np.ndarray:
    """Apply simple binary threshold to grayscale image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    return mask


def apply_adaptive_threshold(image: np.ndarray, block_size: int = 11, C: int = 2) -> np.ndarray:
    """Apply adaptive threshold for varying lighting conditions."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )
    return mask
