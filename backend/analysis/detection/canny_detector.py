"""
Canny edge-based object detection.
Pipeline: Gaussian blur -> Canny edges -> morphological close -> find contours -> area filter.
Fully deterministic; all parameters are explicit and auditable.
"""

from typing import List, Optional
import numpy as np
import cv2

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


class CannyDetector(BaseDetector):
    """Canny edge-based object detector.

    Parameters:
        blur_kernel_size: Gaussian pre-blur kernel size (must be odd). Default 5.
        canny_threshold1: Lower hysteresis threshold. Default 50.
        canny_threshold2: Upper hysteresis threshold. Default 150.
        aperture_size: Sobel operator aperture size (3 or 5). Default 3.
        morph_kernel_size: Closing kernel size to bridge edge gaps. Default 3.
        min_area: Minimum contour area in px². Default 100.
        max_area: Maximum contour area in px². Default 1e7.
        shrink_factor: ROI shrinking factor (0-1). Default 0.0.
        inverse_shrink: Keep outer ring instead of center. Default False.
        shrink_mode: 'percent' (factor toward centroid) or 'distance' (fixed px). Default 'percent'.
        shrink_distance_px: Fixed inset in pixels for 'distance' mode. Default 0.0.
    """

    def __init__(
        self,
        blur_kernel_size: int = 5,
        canny_threshold1: int = 50,
        canny_threshold2: int = 150,
        aperture_size: int = 3,
        morph_kernel_size: int = 3,
        min_area: float = 100.0,
        max_area: float = 1e7,
        shrink_factor: float = 0.0,
        inverse_shrink: bool = False,
        shrink_mode: str = "percent",
        shrink_distance_px: float = 0.0,
    ):
        self.blur_kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        self.canny_threshold1 = canny_threshold1
        self.canny_threshold2 = canny_threshold2
        self.aperture_size = aperture_size if aperture_size in (3, 5) else 3
        self.morph_kernel_size = morph_kernel_size if morph_kernel_size % 2 == 1 else morph_kernel_size + 1
        self.min_area = min_area
        self.max_area = max_area
        self.shrink_factor = max(0.0, min(1.0, shrink_factor))
        self.inverse_shrink = inverse_shrink
        self.shrink_mode = shrink_mode if shrink_mode in ("percent", "distance") else "percent"
        self.shrink_distance_px = max(0.0, float(shrink_distance_px))

    def _apply_shrink(self, contour):
        return apply_shrink(contour, self.shrink_mode, self.shrink_factor, self.shrink_distance_px)

    def detect(self, image: np.ndarray, include_intermediate_masks: bool = False) -> DetectionOutput:
        masks: List[IntermediateMask] = []

        # Step 1: Grayscale + Gaussian blur
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.blur_kernel_size, self.blur_kernel_size), 0)
        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="gaussian_blur",
                description=f"Gaussian blur (kernel={self.blur_kernel_size})",
                image_base64=mask_to_base64(blurred),
            ))

        # Step 2: Canny edge detection
        edges = cv2.Canny(
            blurred,
            self.canny_threshold1,
            self.canny_threshold2,
            apertureSize=self.aperture_size,
        )
        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="canny_edges",
                description=f"Canny edges (t1={self.canny_threshold1}, t2={self.canny_threshold2}, aperture={self.aperture_size})",
                image_base64=mask_to_base64(edges),
            ))

        # Step 3: Morphological close to bridge edge gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_kernel_size, self.morph_kernel_size))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="morphological_close",
                description=f"Morph close (kernel={self.morph_kernel_size})",
                image_base64=mask_to_base64(closed),
            ))

        # Step 4: Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Step 5: Area filter + build results
        detections: List[DetectionResult] = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            centroid = get_contour_centroid(contour)

            shrunk_contour = self._apply_shrink(contour)
            result_contour = shrunk_contour if not self.inverse_shrink else contour
            inner_contour = shrunk_contour if self.inverse_shrink else None

            confidence = min(1.0, area / 10000.0)

            detection = DetectionResult(
                object_id=f"canny_obj_{idx}",
                bounding_box=(x, y, w, h),
                contour=result_contour,
                area=area,
                confidence=confidence,
                centroid=centroid,
                inner_contour=inner_contour,
            )
            detections.append(detection)

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)

        return DetectionOutput(
            detections=detections,
            intermediate_masks=masks if include_intermediate_masks else [],
        )
