"""
Distance transform + watershed object detection.
Pipeline: color threshold -> morphological opening (separate loose crumbs)
          -> distance transform -> local maxima as markers -> watershed segmentation
          -> filter basins by area/shape.

Deterministic; separates touching objects and attached debris at narrowest connection points.
"""

from typing import List, Optional, Tuple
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


class WatershedDetector(BaseDetector):
    """Watershed-based object detector using distance transform for marker generation.

    Parameters:
        color_space: Color space for initial thresholding ('hsv', 'lab', 'rgb', 'gray', 'lch').
        lower_threshold: Lower bound tuple for color thresholding.
        upper_threshold: Upper bound tuple for color thresholding.
        opening_kernel_size: Kernel size for morphological opening to separate loose crumbs. Default 5.
        marker_min_distance: Minimum distance between object center markers (prevents over-segmentation). Default 30.
        min_basin_area: Minimum watershed basin area in px². Default 100.
        max_area: Maximum contour area in px². Default 1e7.
        shrink_factor: ROI shrinking factor (0-1). Default 0.0.
        inverse_shrink: Keep outer ring instead of center. Default False.
        shrink_mode: 'percent' (factor toward centroid) or 'distance' (fixed px). Default 'percent'.
        shrink_distance_px: Fixed inset in pixels for 'distance' mode. Default 0.0.
    """

    def __init__(
        self,
        color_space: str = "hsv",
        lower_threshold: Tuple[int, ...] = (0, 100, 100),
        upper_threshold: Tuple[int, ...] = (15, 255, 255),
        opening_kernel_size: int = 5,
        marker_min_distance: int = 30,
        min_basin_area: float = 100.0,
        max_area: float = 1e7,
        shrink_factor: float = 0.0,
        inverse_shrink: bool = False,
        shrink_mode: str = "percent",
        shrink_distance_px: float = 0.0,
    ):
        self.color_space = color_space.lower()
        self.lower_threshold = lower_threshold
        self.upper_threshold = upper_threshold
        self.opening_kernel_size = opening_kernel_size if opening_kernel_size % 2 == 1 else opening_kernel_size + 1
        self.marker_min_distance = marker_min_distance
        self.min_basin_area = min_basin_area
        self.max_area = max_area
        self.shrink_factor = max(0.0, min(1.0, shrink_factor))
        self.inverse_shrink = inverse_shrink
        self.shrink_mode = shrink_mode if shrink_mode in ("percent", "distance") else "percent"
        self.shrink_distance_px = max(0.0, float(shrink_distance_px))

    def _apply_shrink(self, contour):
        return apply_shrink(contour, self.shrink_mode, self.shrink_factor, self.shrink_distance_px)

    def detect(self, image: np.ndarray, include_intermediate_masks: bool = False) -> DetectionOutput:
        masks: List[IntermediateMask] = []

        # Step 1: Color threshold to get initial binary mask
        converted = self._convert_color_space(image)

        if self.color_space == "gray":
            lo_val = int(self.lower_threshold[0])
            up_val = int(self.upper_threshold[0])
            initial_mask = cv2.inRange(converted, lo_val, up_val)
        else:
            lower_arr = np.clip(np.array([int(x) for x in self.lower_threshold]), 0, 255).astype(np.uint8)
            upper_arr = np.clip(np.array([int(x) for x in self.upper_threshold]), 0, 255).astype(np.uint8)
            initial_mask = cv2.inRange(converted, lower_arr, upper_arr)

        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="initial_threshold",
                description=f"Color threshold in {self.color_space.upper()} space",
                image_base64=mask_to_base64(initial_mask),
            ))

        # Step 2: Morphological opening to separate loose crumbs from main objects
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.opening_kernel_size, self.opening_kernel_size))
        opened = cv2.morphologyEx(initial_mask, cv2.MORPH_OPEN, kernel)

        # Also do a closing to fill small holes inside objects
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="after_opening",
                description=f"Morph open+close (kernel={self.opening_kernel_size}) to separate crumbs",
                image_base64=mask_to_base64(closed),
            ))

        # Step 3: Distance transform on the cleaned mask
        dist_transform = cv2.distanceTransform(closed, cv2.DIST_L2, 5)
        dist_norm = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="distance_transform",
                description="Distance transform (L2 metric)",
                image_base64=mask_to_base64(dist_norm),
            ))

        # Step 4: Find markers — local maxima of distance transform
        # Threshold the distance transform to find sure foreground regions
        max_dist = float(np.max(dist_transform)) if np.max(dist_transform) > 0 else 1.0
        marker_threshold = max(2, max_dist * 0.3)

        _, sure_fg = cv2.threshold(dist_transform, marker_threshold, 255, cv2.THRESH_BINARY)
        sure_fg = sure_fg.astype(np.uint8)

        # Find connected components in sure foreground to get individual markers
        num_markers, marker_labels = cv2.connectedComponents(sure_fg)

        # Ensure minimum distance between markers by filtering small components
        if num_markers > 1:
            filtered_markers = np.zeros_like(marker_labels)
            for label_idx in range(1, num_markers):
                component_mask = (marker_labels == label_idx).astype(np.uint8) * 255
                area = cv2.countNonZero(component_mask)
                if area >= self.marker_min_distance:
                    filtered_markers[component_mask > 0] = label_idx

            marker_labels = filtered_markers

        # Increment all labels by 1 (watershed requires background=0, objects>=1)
        marker_labels = marker_labels + 1

        # Mark unknown region as 0
        sure_bg = cv2.dilate(closed, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg.astype(np.uint8))
        _, unknown_mask = cv2.threshold(unknown, 0, 255, cv2.THRESH_BINARY)
        marker_labels[unknown_mask > 0] = 0

        if include_intermediate_masks:
            # Visualize markers as colored image for debugging
            vis_markers = cv2.applyColorMap((marker_labels * (255 / max(1, np.max(marker_labels)))).astype(np.uint8), cv2.COLORMAP_JET)
            masks.append(IntermediateMask(
                step="markers",
                description=f"Watershed markers (threshold={marker_threshold:.1f}, min_dist={self.marker_min_distance})",
                image_base64=mask_to_base64(vis_markers),
            ))

        # Step 5: Watershed segmentation
        # Convert to float32 for watershed (required by OpenCV)
        image_copy = image.copy()
        marker_labels_32 = marker_labels.astype(np.int32)
        cv2.watershed(image_copy, marker_labels_32)

        # Step 6: Extract individual object contours from watershed result
        # Each unique label > 1 is a separate segment
        final_mask = np.zeros_like(closed)
        detections: List[DetectionResult] = []
        obj_idx = 0

        unique_labels = np.unique(marker_labels_32)
        for label_val in unique_labels:
            if label_val <= 1:
                continue

            segment_mask = (marker_labels_32 == label_val).astype(np.uint8) * 255
            seg_area = cv2.countNonZero(segment_mask)

            if seg_area < self.min_basin_area or seg_area > self.max_area:
                continue

            contours, _ = cv2.findContours(segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_basin_area or area > self.max_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                centroid = get_contour_centroid(contour)

                shrunk_contour = self._apply_shrink(contour)
                result_contour = shrunk_contour if not self.inverse_shrink else contour
                inner_contour = shrunk_contour if self.inverse_shrink else None

                confidence = min(1.0, area / 10000.0)

                detection = DetectionResult(
                    object_id=f"ws_obj_{obj_idx}",
                    bounding_box=(x, y, w, h),
                    contour=result_contour,
                    area=area,
                    confidence=confidence,
                    centroid=centroid,
                    inner_contour=inner_contour,
                )
                detections.append(detection)

                final_mask = cv2.bitwise_or(final_mask, segment_mask)
                obj_idx += 1

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)

        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="final_watershed",
                description=f"Watershed result ({len(detections)} objects detected)",
                image_base64=mask_to_base64(final_mask),
            ))

        return DetectionOutput(
            detections=detections,
            intermediate_masks=masks if include_intermediate_masks else [],
        )

    def _convert_color_space(self, image: np.ndarray) -> np.ndarray:
        """Convert BGR image to the configured color space."""
        cs = self.color_space.lower()
        if cs in ("hsl", "hsv"):
            return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        elif cs == "rgb":
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif cs == "lab":
            return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        elif cs == "gray":
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif cs == "lch":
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
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
