"""
Transformer-based object detector (RF-DETR) for grounded segmentation.

Runs the RF-DETR ONNX export under onnxruntime (CPU only), producing
detection tuples: (x1, y1, x2, y2, confidence, class_id).

Supported export layouts (auto-detected from session outputs):
  1. HF transformers export: pred_boxes [B,N,4] (normalized cx,cy,w,h) +
     logits [B,N,C]; optionally target_sizes [B,2]. Boxes are converted with the
     HF post_process_object_detection convention (normalized * original size).
   2. Post-processed single output [B,N,6] (x1,y1,x2,y2,score,label) — boxes
      are in model-input coordinates and get rescaled to the original image here.

Class names are resolved from a class_names.json sidecar next to the model
(written by training/scripts/6_export_onnx.py for fine-tuned models), falling
back to the COCO 80 list. A third-party export with dynamic H/W axes may need
an optional input_size.json sidecar ({"height": H, "width": W}) to state the
size its traced graph constants actually accept.
"""

from typing import Dict, List, Optional, Tuple
import json
import os
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)

from .coco_classes import COCO_CLASSES


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_class_names(model_path: str) -> List[str]:
    """Load class names from class_names.json sidecar, else COCO-80."""
    sidecar = os.path.join(os.path.dirname(os.path.abspath(model_path)), "class_names.json")
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, "r", encoding="utf-8") as f:
                names = json.load(f)
            if isinstance(names, list) and all(isinstance(n, str) for n in names):
                return names
            logger.warning("class_names.json at %s is not a list of strings — using COCO", sidecar)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read class_names.json at %s: %s — using COCO", sidecar, e)
    return list(COCO_CLASSES)


def load_input_size(model_path: str) -> Optional[Dict[str, int]]:
    """Read optional input_size.json sidecar ({"height": H, "width": W}).

    Third-party ONNX exports often declare dynamic H/W axes yet bake fixed
    window-attention reshape constants into the graph, so only the traced size
    actually runs. The sidecar lets such a model state that size. Returns None
    when absent/invalid.
    """
    sidecar = os.path.join(os.path.dirname(os.path.abspath(model_path)), "input_size.json")
    if not os.path.isfile(sidecar):
        return None
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            data = json.load(f)
        h, w = data.get("height"), data.get("width")
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            return {"height": h, "width": w}
        logger.warning("input_size.json at %s missing positive int height/width — ignoring", sidecar)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to read input_size.json at %s: %s — ignoring", sidecar, e)
    return None


class TransformerDetector:
    """NMS-free DETR-family detector on ONNX Runtime (CPUExecutionProvider).

    Parameters:
        model_path: Path to detector ONNX file.
        confidence_threshold: Minimum class score to keep. Default 0.25.
        max_detections: Hard cap on returned detections. Default 300.
        class_names: Optional explicit class name list (overrides sidecar/COCO).
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.25,
        max_detections: int = 300,
        class_names: Optional[List[str]] = None,
    ):
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Detector model not found: {model_path}")

        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections
        self.class_names = class_names or load_class_names(model_path)

        logger.info("Loading transformer detector ONNX from %s", model_path)
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

        input_info = self.session.get_inputs()[0]
        # Dynamic-axis exports report strings instead of ints. Prefer an
        # input_size.json sidecar (fixed graph constants); else fall back to
        # 560 (RF-DETR common training/inference size).
        override = load_input_size(model_path)
        default_h = override["height"] if override else 560
        default_w = override["width"] if override else 560
        self.input_height = input_info.shape[2] if isinstance(input_info.shape[2], int) else default_h
        self.input_width = input_info.shape[3] if isinstance(input_info.shape[3], int) else default_w
        self._input_name = input_info.name
        self._decode_mode: Optional[str] = None  # 'hf' | 'combined'

    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Resize BGR image to model input size with ImageNet normalization.

        DETR-family exports expect direct resize (no letterbox) + RGB +
        (x/255 - mean)/std.

        Returns:
            (input_tensor, scale_x, scale_y) — scales map model-input px → original px.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        resized = cv2.resize(image_rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis]
        return tensor, w / self.input_width, h / self.input_height

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def _decode_hf(
        self,
        pred_boxes: np.ndarray,
        logits: np.ndarray,
        target_sizes: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[int, int, int, int, float, int]]:
        """Decode HF layout: normalized cxcywh + class logits → xyxy tuples."""
        boxes = pred_boxes[0]      # [N, 4] cx,cy,w,h normalized
        scores = logits[0]         # [N, C]
        if scores.shape[-1] != len(self.class_names):
            logger.warning(
                "Detector has %d logit columns but %d class names — truncating class list to logits",
                scores.shape[-1], len(self.class_names),
            )
            scores = scores[:, :len(self.class_names)]

        scores = self._sigmoid(scores)
        max_scores = np.max(scores, axis=1)
        classes = np.argmax(scores, axis=1)

        mask = max_scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        boxes = boxes[mask]
        max_scores = max_scores[mask]
        classes = classes[mask]

        # HF convention: normalized coords scale by target (original) size.
        if target_sizes is not None:
            out_w = float(target_sizes[0, 1])
            out_h = float(target_sizes[0, 0])
        else:
            out_w, out_h = float(orig_w), float(orig_h)

        cx, cy, bw, bh = boxes[:, 0] * out_w, boxes[:, 1] * out_h, boxes[:, 2] * out_w, boxes[:, 3] * out_h
        x1 = np.clip(cx - bw / 2, 0, out_w)
        y1 = np.clip(cy - bh / 2, 0, out_h)
        x2 = np.clip(cx + bw / 2, 0, out_w)
        y2 = np.clip(cy + bh / 2, 0, out_h)

        results = []
        for i in range(len(x1)):
            if x2[i] <= x1[i] or y2[i] <= y1[i]:
                continue
            results.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]),
                            float(max_scores[i]), int(classes[i])))
        return results

    def _decode_combined(
        self,
        raw: np.ndarray,
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[int, int, int, int, float, int]]:
        """Decode post-processed [N, 6] (xyxy in model-input px, score, label)."""
        raw = np.asarray(raw).squeeze()
        if raw.ndim != 2 or raw.shape[1] < 6:
            return []

        results = []
        for i in range(len(raw)):
            conf = float(raw[i, 4])
            if conf < self.confidence_threshold:
                continue
            cls_id = int(raw[i, 5])
            x1 = max(0, min(float(raw[i, 0]) * scale_x, orig_w))
            y1 = max(0, min(float(raw[i, 1]) * scale_y, orig_h))
            x2 = max(0, min(float(raw[i, 2]) * scale_x, orig_w))
            y2 = max(0, min(float(raw[i, 3]) * scale_y, orig_h))
            if x2 <= x1 or y2 <= y1:
                continue
            results.append((int(x1), int(y1), int(x2), int(y2), conf, cls_id))
        return results

    def _classify_outputs(self, outputs: List[np.ndarray]) -> None:
        """Pick decode mode from output shapes (once per session)."""
        if len(outputs) >= 2:
            shapes = [o.shape for o in outputs]
            has_boxes = any(o.ndim == 3 and o.shape[-1] == 4 for o in outputs)
            has_logits = any(o.ndim == 3 and o.shape[-1] >= 2 and o.shape[-1] != 4 for o in outputs)
            if has_boxes and has_logits:
                self._decode_mode = "hf"
                logger.info("Transformer detector output format: HF (pred_boxes+logits) %s", shapes)
                return
        if outputs[0].ndim >= 2 and outputs[0].shape[-1] == 6:
            self._decode_mode = "combined"
            logger.info("Transformer detector output format: combined [N,6] %s", outputs[0].shape)
            return
        logger.warning("Unrecognized detector output shapes: %s", [o.shape for o in outputs])
        self._decode_mode = None

    def detect(
        self,
        image: np.ndarray,
        class_ids: Optional[List[int]] = None,
    ) -> List[Tuple[int, int, int, int, float, int]]:
        """Run detection on a BGR image.

        Args:
            image: BGR input image (H, W, 3) uint8
            class_ids: Optional list of class IDs to keep. None = all classes.

        Returns:
            List of (x1, y1, x2, y2, confidence, class_id) in original image coords
        """
        h_img, w_img = image.shape[:2]
        tensor, scale_x, scale_y = self.preprocess(image)
        outputs = self.session.run(None, {self._input_name: tensor})

        if self._decode_mode is None:
            self._classify_outputs(outputs)
            if self._decode_mode is None:
                return []

        if self._decode_mode == "hf":
            pred_boxes = logits = target_sizes = None
            for o in outputs:
                o = np.asarray(o)
                if o.ndim == 3 and o.shape[-1] == 4 and pred_boxes is None:
                    pred_boxes = o
                elif o.ndim == 3 and o.shape[-1] >= 2 and (o.shape[-1] != 4 or pred_boxes is None):
                    if logits is None:
                        logits = o
                elif o.ndim == 2 and o.shape[-1] == 2 and target_sizes is None:
                    target_sizes = o
            if pred_boxes is None or logits is None:
                return []
            detections = self._decode_hf(pred_boxes, logits, target_sizes, w_img, h_img)
        else:
            detections = self._decode_combined(outputs[0], scale_x, scale_y, w_img, h_img)

        # Highest confidence first, cap, optional class filter
        detections.sort(key=lambda d: d[4], reverse=True)
        detections = detections[: self.max_detections]
        if class_ids is not None:
            detections = [d for d in detections if d[5] in class_ids]
        return detections

    def resolve_prompt_classes(self, text_prompt: str) -> List[int]:
        """Map a comma-separated text prompt to this model's class IDs.

        Mirrors the historical COCO substring behaviour but against the
        detector's own class list (fine-tuned models carry domain class names).
        """
        matched: List[int] = []
        for word in (w.strip().lower() for w in text_prompt.split(",")):
            if not word:
                continue
            for idx, name in enumerate(self.class_names):
                name_l = name.lower()
                if word == name_l or word in name_l or name_l in word:
                    matched.append(idx)
                    break
        return sorted(set(matched))

    def get_class_name(self, class_id: int) -> str:
        """Get class name by ID."""
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"
