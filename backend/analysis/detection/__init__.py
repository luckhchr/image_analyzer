"""Detection module — exports all detector classes, base types, and post-processing utilities."""

from .base_detector import (
    BaseDetector,
    DetectionResult,
    DetectionOutput,
    IntermediateMask,
    mask_to_base64,
    get_contour_centroid,
    shrink_contour,
    shrink_contour_distance,
    apply_shrink,
)
from .threshold_detector import ThresholdDetector, ColorSpace, ThresholdRange
from .canny_detector import CannyDetector
from .watershed_detector import WatershedDetector
from .onnx_segmenter import OnnxSegmenter
from .nanosam_detector import NanoSAMDetector
from .transformer_detector import TransformerDetector
from .coco_classes import COCO_CLASSES
from .model_factory import (
    AIModelFactory,
    register_default_models,
    get_detector_model_path,
)

__all__ = [
    # Base types
    "BaseDetector",
    "DetectionResult",
    "DetectionOutput",
    "IntermediateMask",
    "mask_to_base64",
    "get_contour_centroid",
    "shrink_contour",
    "shrink_contour_distance",
    "apply_shrink",
    # Detectors
    "ThresholdDetector",
    "ColorSpace",
    "ThresholdRange",
    "CannyDetector",
    "WatershedDetector",
    # AI segmentation (ONNX)
    "OnnxSegmenter",
    "NanoSAMDetector",
    "TransformerDetector",
    "COCO_CLASSES",
    "AIModelFactory",
    "register_default_models",
    "get_detector_model_path",
]
