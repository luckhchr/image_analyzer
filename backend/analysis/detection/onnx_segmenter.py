"""
Base ONNX inference class for SAM-compatible segmentation models.
Handles image encoder + mask decoder pipeline with onnxruntime (CPU).
"""

from typing import List, Optional, Tuple
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


class OnnxSegmenter:
    """Base ONNX inference engine for SAM-compatible models.

    Two-model architecture:
      1. Image encoder — produces image embeddings from resized+normalized input
      2. Mask decoder — produces binary masks from embeddings + prompts (points/bboxes)

    All inference runs on CPU via onnxruntime.
    """

    def __init__(
        self,
        encoder_path: str,
        decoder_path: str,
        encoder_size: int = 1024,
        orig_encoder_size: int = 1024,
    ):
        import onnxruntime as ort

        logger.info("Loading ONNX image encoder from %s", encoder_path)
        self.encoder_session = ort.InferenceSession(
            encoder_path, providers=["CPUExecutionProvider"]
        )

        logger.info("Loading ONNX mask decoder from %s", decoder_path)
        self.decoder_session = ort.InferenceSession(
            decoder_path, providers=["CPUExecutionProvider"]
        )

        self.encoder_size = encoder_size
        self.orig_encoder_size = orig_encoder_size

    def preprocess_image(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Preprocess BGR image for SAM image encoder.

        Resize to fit within encoder_size while preserving aspect ratio,
        zero-pad to square, normalize with ImageNet stats.

        Returns:
            (input_tensor, scale_factor) where input_tensor is [1, 3, H, W] float32
            and scale_factor = original_max_dim / encoder_size
        """
        h, w = image_bgr.shape[:2]
        max_dim = max(h, w)
        scale = self.encoder_size / max_dim

        if max_dim > self.encoder_size:
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = image_bgr.copy()

        padded = np.zeros((self.encoder_size, self.encoder_size, 3), dtype=np.float32)
        padded[:resized.shape[0], :resized.shape[1]] = resized

        rgb = cv2.cvtColor(padded.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32)

        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        normalized = (rgb - mean) / std

        tensor = normalized.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        return tensor, scale

    def run_encoder(self, image_tensor: np.ndarray) -> np.ndarray:
        """Run image encoder ONNX model. Returns image embeddings."""
        input_name = self.encoder_session.get_inputs()[0].name
        features = self.encoder_session.run(None, {input_name: image_tensor})[0]
        return features

    def bbox_to_point_prompt(
        self, bboxes: List[Tuple[int, int, int, int]], scale: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert bounding boxes to SAM point prompts.

        Each bbox [x1, y1, x2, y2] becomes two points with labels 2 (top-left) and 3 (bottom-right).

        Args:
            bboxes: List of (x1, y1, x2, y2) in original image coordinates
            scale: Scale factor from preprocess_image

        Returns:
            (points as float32 [N, 2], point_labels as int64 [N])
        """
        points_list = []
        labels_list = []

        for x1, y1, x2, y2 in bboxes:
            sx1 = x1 * scale
            sy1 = y1 * scale
            sx2 = x2 * scale
            sy2 = y2 * scale
            points_list.extend([[sx1, sy1], [sx2, sy2]])
            labels_list.extend([2, 3])

        if not points_list:
            return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int64)

        return (
            np.array(points_list, dtype=np.float32),
            np.array(labels_list, dtype=np.int64),
        )

    def run_decoder(
        self,
        features: np.ndarray,
        points: Optional[np.ndarray],
        point_labels: Optional[np.ndarray],
        orig_im_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Run mask decoder ONNX model.

        Args:
            features: Image embeddings from encoder [1, C, 64, 64] or similar
            points: Scaled point coordinates [N, 2] float32
            point_labels: Point labels [N] int64 (0=bg, 1=fg, 2=bbox_tl, 3=bbox_br)
            orig_im_size: Original image size (H, W) for mask post-processing

        Returns:
            (iou_predictions, low_res_masks, full_res_masks_or_None) as numpy arrays.
            When decoder has orig_im_size input, it outputs full-res masks directly.
        """
        input_names = {i.name: i for i in self.decoder_session.get_inputs()}

        if points is not None and len(points) > 0:
            # points: [N, 2] = single prompt, or [B, N, 2] = batch of prompts (one per object)
            point_coords = points if points.ndim == 3 else points[np.newaxis]
            point_labels_arr = point_labels if point_labels.ndim == 2 else point_labels[np.newaxis]
        else:
            point_coords = np.zeros((1, 0, 2), dtype=np.float32)
            point_labels_arr = np.zeros((1, 0), dtype=np.int64)

        mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        has_mask_input = np.array([0], dtype=np.float32)

        feeds = {
            "image_embeddings": features,
            "point_coords": point_coords,
            "point_labels": point_labels_arr,
            "mask_input": mask_input,
            "has_mask_input": has_mask_input,
        }

        # Add orig_im_size if the decoder expects it (SamOnnxModel)
        if "orig_im_size" in input_names:
            h, w = orig_im_size or (self.encoder_size, self.encoder_size)
            feeds["orig_im_size"] = np.array([h, w], dtype=np.int64)

        outputs = self.decoder_session.run(None, feeds)
        output_names = [o.name for o in self.decoder_session.get_outputs()]

        # Detect output format by name/shape:
        # MobileSAM decoder with orig_im_size: [masks_full_res, iou_scores, low_res_masks]
        #   masks: [batch, 4, H, W]  iou: [batch, 4]  low_res: [batch, 4, 256, 256]
        # Standard SAM decoder: [iou_scores, low_res_masks]
        if len(outputs) == 3 and (
            "masks" in output_names
            or (outputs[0].ndim == 4 and outputs[0].shape[-1] > 256)
        ):
            full_res_masks = outputs[0]   # [batch, 4, H, W]
            iou_preds = outputs[1]        # [batch, 4]
            low_res_masks = outputs[2]    # [batch, 4, 256, 256]
            return iou_preds, low_res_masks, full_res_masks
        else:
            iou_preds = outputs[0]
            low_res_masks = outputs[1]
            return iou_preds, low_res_masks, None

    def upscale_mask(
        self, mask: np.ndarray, original_shape: Tuple[int, int], scale: float
    ) -> np.ndarray:
        """Upscale decoder output mask back to original image size.

        The decoder outputs a 256x256 mask that was computed on the padded/resized image.
        This crops to the valid region and resizes to original dimensions.

        Args:
            mask: Low-res mask [1, 1, 256, 256] or similar from decoder
            original_shape: (H, W) of original image
            scale: Scale factor from preprocess_image

        Returns:
            Binary mask at original resolution [H, W] uint8 (0/255)
        """
        orig_h, orig_w = original_shape
        encoder_size = self.encoder_size

        valid_h = int(orig_h * scale)
        valid_w = int(orig_w * scale)

        if len(mask.shape) == 4:
            mask = mask[0, 0]
        elif len(mask.shape) == 3:
            mask = mask[0]

        cropped = mask[:valid_h, :valid_w]

        upscaled = cv2.resize(
            cropped.astype(np.float32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        binary = (upscaled > 0).astype(np.uint8) * 255
        return binary

    def mask_to_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        """Extract contours from a binary mask.

        Args:
            mask: Binary mask [H, W] uint8 (0/255)

        Returns:
            List of OpenCV contour arrays (N, 1, 2) int32
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return list(contours)
