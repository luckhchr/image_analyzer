"""
NanoSAM detector — ONNX-based segmentation using NanoSAM image encoder + MobileSAM mask decoder.
Extends OnnxSegmenter for multi-object detection from bounding boxes or point prompts.
"""

from typing import List, Optional, Tuple
import numpy as np
import cv2
import logging

from .base_detector import (
    BaseDetector,
    DetectionResult,
    DetectionOutput,
    IntermediateMask,
    mask_to_base64,
    get_contour_centroid,
)
from .onnx_segmenter import OnnxSegmenter

logger = logging.getLogger(__name__)


class NanoSAMDetector(BaseDetector):
    """NanoSAM-based object detector using ONNX runtime (CPU).

    Supports two input modes:
      1. Bounding boxes — from object detections, existing threshold/canny/watershed results, or manual ROI
      2. Point prompts — user-clicked foreground/background points

    Parameters:
        encoder_path: Path to image encoder ONNX file (e.g., resnet18_image_encoder.onnx)
        decoder_path: Path to mask decoder ONNX file (e.g., mobile_sam_mask_decoder.onnx)
        min_area: Minimum contour area in px². Default 100.
        max_area: Maximum contour area in px². Default 1e7.
        mask_threshold: Threshold for binary mask from decoder output. Default 0.0.
    """

    def __init__(
        self,
        encoder_path: str,
        decoder_path: str,
        min_area: float = 100.0,
        max_area: float = 1e7,
        mask_threshold: float = 0.0,
    ):
        self.segmenter = OnnxSegmenter(
            encoder_path=encoder_path,
            decoder_path=decoder_path,
        )
        self.min_area = min_area
        self.max_area = max_area
        self.mask_threshold = mask_threshold

    def detect(self, image: np.ndarray, include_intermediate_masks: bool = False) -> DetectionOutput:
        """Satisfies BaseDetector ABC — single-prompt detection (no-op entry point).

        For multi-object use detect_from_bboxes() or detect_from_points().
        This method raises NotImplementedError; the API routes call the appropriate method.
        """
        raise NotImplementedError(
            "NanoSAMDetector.detect() requires prompts. Use detect_from_bboxes() or detect_from_points()."
        )

    def _run_encoder_once(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run image encoder (cached per-image). Returns (features, scale)."""
        tensor, scale = self.segmenter.preprocess_image(image)
        features = self.segmenter.run_encoder(tensor)
        return features, scale

    def detect_from_bboxes(
        self,
        image: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        include_intermediate_masks: bool = False,
    ) -> DetectionOutput:
        """Segment objects from bounding box prompts.

        Args:
            image: BGR input image
            bboxes: List of (x1, y1, x2, y2) in original image coordinates
            include_intermediate_masks: Capture intermediate masks for debugging

        Returns:
            DetectionOutput with one detection per bbox that produced a valid mask
        """
        if not bboxes:
            return DetectionOutput(detections=[], intermediate_masks=[])

        masks: List[IntermediateMask] = []
        detections: List[DetectionResult] = []

        features, scale = self._run_encoder_once(image)
        orig_h, orig_w = image.shape[:2]

        # Batched prompt: one decoder batch element per bbox (2 points each:
        # label 2 = top-left, label 3 = bottom-right). The decoder's batch
        # dimension is per-object — flattening all boxes into one prompt makes
        # it try to fit a single mask to every box at once.
        point_coords = np.array(
            [
                [[x1 * scale, y1 * scale], [x2 * scale, y2 * scale]]
                for x1, y1, x2, y2 in bboxes
            ],
            dtype=np.float32,
        )
        point_labels = np.full((len(bboxes), 2), 0, dtype=np.int64)
        point_labels[:, 0] = 2
        point_labels[:, 1] = 3

        iou_preds, low_res_masks, full_res_masks = self.segmenter.run_decoder(
            features, point_coords, point_labels, orig_im_size=(orig_h, orig_w)
        )

        # Collect raw detections from all mask outputs
        raw_detections: List[Tuple[DetectionResult, np.ndarray]] = []  # (det, binary_mask)

        def _process_mask(iou_val: float, binary_mask: np.ndarray, desc: str):
            """Extract best contour from a binary mask and add to raw detections."""
            contours = self.segmenter.mask_to_contours(binary_mask)
            if not contours:
                return
            # Pick the largest valid contour (skip fragments)
            best_contour = None
            best_area = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if self.min_area <= area <= self.max_area and area > best_area:
                    best_contour = contour
                    best_area = area
            if best_contour is None:
                return
            x, y, w, h = cv2.boundingRect(best_contour)
            centroid = get_contour_centroid(best_contour)
            confidence = min(1.0, max(0.0, iou_val))
            det = DetectionResult(
                object_id=f"sam_obj_{len(raw_detections)}",
                bounding_box=(x, y, w, h),
                contour=best_contour, area=best_area, confidence=confidence, centroid=centroid,
            )
            raw_detections.append((det, binary_mask))

        # iou_preds: [batch, 4] — one row per bbox prompt, 4 mask candidates each
        if iou_preds.ndim != 2:
            logger.warning("Unexpected decoder iou shape: %s", iou_preds.shape)
            return DetectionOutput(detections=[], intermediate_masks=masks)

        for i in range(iou_preds.shape[0]):
            mi = int(np.argmax(iou_preds[i]))
            iou_val = float(iou_preds[i, mi])

            if full_res_masks is not None:
                mask_flat = full_res_masks[i, mi]
                binary_mask = (mask_flat > self.mask_threshold).astype(np.uint8) * 255
            else:
                binary_mask = self.segmenter.upscale_mask(
                    low_res_masks[i, mi], (orig_h, orig_w), scale
                )

            if include_intermediate_masks:
                masks.append(IntermediateMask(
                    step=f"mask_prompt_{i}",
                    description=f"SAM mask for bbox {i} (IoU={iou_val:.3f})",
                    image_base64=mask_to_base64(binary_mask),
                ))

            _process_mask(iou_val, binary_mask, f"bbox_{i}")

        # NMS-style IoU filtering: remove overlapping detections, keep highest confidence
        def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
            intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
            union = np.logical_or(mask_a > 0, mask_b > 0).sum()
            return float(intersection / union) if union > 0 else 0.0

        kept: List[Tuple[DetectionResult, np.ndarray]] = []
        for det, bm in sorted(raw_detections, key=lambda x: -x[0].confidence):
            overlap = False
            for _, kept_bm in kept:
                if _mask_iou(bm, kept_bm) > 0.5:
                    overlap = True
                    break
            if not overlap:
                kept.append((det, bm))

        # Re-index object IDs after NMS
        detections = [d for d, _ in kept]
        for idx, det in enumerate(detections):
            det.object_id = f"sam_obj_{idx}"

        detections.sort(key=lambda d: d.confidence, reverse=True)

        if include_intermediate_masks and detections:
            final_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for det in detections:
                mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                cv2.drawContours(mask, [det.contour], -1, 255, -1)
                final_mask = cv2.bitwise_or(final_mask, mask)
            masks.append(IntermediateMask(
                step="final_sam",
                description=f"SAM segmentation result ({len(detections)} objects)",
                image_base64=mask_to_base64(final_mask),
            ))

        return DetectionOutput(
            detections=detections,
            intermediate_masks=masks if include_intermediate_masks else [],
        )

    def detect_from_points(
        self,
        image: np.ndarray,
        point_coords: List[Tuple[int, int]],
        point_labels: List[int],
        include_intermediate_masks: bool = False,
    ) -> DetectionOutput:
        """Segment objects from point prompts.

        Args:
            image: BGR input image
            point_coords: List of (x, y) in original image coordinates
            point_labels: Corresponding labels — 0=background, 1=foreground
            include_intermediate_masks: Capture intermediate masks for debugging

        Returns:
            DetectionOutput with detections from the best mask output
        """
        if not point_coords:
            return DetectionOutput(detections=[], intermediate_masks=[])

        masks: List[IntermediateMask] = []
        detections: List[DetectionResult] = []

        features, scale = self._run_encoder_once(image)
        orig_h, orig_w = image.shape[:2]

        scaled_points = np.array(
            [[x * scale, y * scale] for x, y in point_coords], dtype=np.float32
        )
        labels_arr = np.array(point_labels, dtype=np.int64)

        iou_preds, low_res_masks, full_res_masks = self.segmenter.run_decoder(
            features, scaled_points, labels_arr, orig_im_size=(orig_h, orig_w)
        )

        # Pick best mask by IoU score
        if iou_preds.ndim >= 3:
            best_mask_idx = int(np.argmax(iou_preds[0]))
            confidence_val = float(iou_preds.flatten()[best_mask_idx])
            if full_res_masks is not None:
                binary_mask = (full_res_masks[0, best_mask_idx] > self.mask_threshold).astype(np.uint8) * 255
            else:
                binary_mask = self.segmenter.upscale_mask(
                    low_res_masks[:, :, best_mask_idx], (orig_h, orig_w), scale
                )
        else:
            best_idx = int(np.argmax(iou_preds[0]))
            confidence_val = float(iou_preds[0, best_idx])
            if full_res_masks is not None:
                binary_mask = (full_res_masks[0, best_idx] > self.mask_threshold).astype(np.uint8) * 255
            else:
                binary_mask = self.segmenter.upscale_mask(
                    low_res_masks[:, best_idx:best_idx + 1], (orig_h, orig_w), scale
                )

        if include_intermediate_masks:
            masks.append(IntermediateMask(
                step="sam_point_mask",
                description=f"SAM mask from {len(point_coords)} point(s) (IoU={confidence_val:.3f})",
                image_base64=mask_to_base64(binary_mask),
            ))

        contours = self.segmenter.mask_to_contours(binary_mask)

        obj_idx = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            centroid = get_contour_centroid(contour)

            confidence = confidence_val

            detection = DetectionResult(
                object_id=f"sam_pt_obj_{obj_idx}",
                bounding_box=(x, y, w, h),
                contour=contour,
                area=area,
                confidence=confidence,
                centroid=centroid,
            )
            detections.append(detection)
            obj_idx += 1

        detections.sort(key=lambda d: d.confidence, reverse=True)

        return DetectionOutput(
            detections=detections,
            intermediate_masks=masks if include_intermediate_masks else [],
        )
