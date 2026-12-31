"""
Model factory — registry for SAM segmentation models and object detectors.
Maps model names to their ONNX encoder/decoder paths (SAM) or ONNX file paths
(detector: RF-DETR).
"""

import os
from typing import Dict, Optional, Tuple


class AIModelFactory:
    """Registry for AI segmentation models and detectors.

    Each SAM model is identified by a name and maps to (encoder_path, decoder_path).
    Each detector maps a name to a single ONNX path.
    Default registration includes NanoSAM pointing to config/models/nanosam/.
    """

    _models: Dict[str, Tuple[str, str]] = {}
    _detectors: Dict[str, str] = {}

    @classmethod
    def register_model(
        cls, name: str, encoder_path: str, decoder_path: str
    ) -> None:
        """Register a new model variant."""
        cls._models[name] = (encoder_path, decoder_path)

    @classmethod
    def get_sam_paths(cls, model_name: str) -> Tuple[str, str]:
        """Get encoder and decoder paths for a registered model.

        Raises:
            ValueError: If model_name is not registered or models are missing.
        """
        if model_name not in cls._models:
            available = ", ".join(cls._models.keys()) or "none"
            hint = (
                "\nModels may not be exported yet. Run:\n"
                "  Docker: docker compose up --build\n"
                "  Local: python backend/scripts/download_models.py (see instructions)"
            ) if not cls._models else ""
            raise ValueError(
                f"Unknown SAM model '{model_name}'. Available: {available}.{hint}"
            )
        return cls._models[model_name]

    @classmethod
    def list_models(cls) -> Dict[str, Tuple[str, str]]:
        """Return all registered models."""
        return dict(cls._models)

    @classmethod
    def register_detector(cls, name: str, model_path: str) -> None:
        """Register an object-detector ONNX (RF-DETR)."""
        cls._detectors[name] = model_path

    @classmethod
    def get_detector_path(cls, name: str) -> str:
        """Get the ONNX path for a registered detector.

        Raises:
            ValueError: If the detector name is not registered.
        """
        if name not in cls._detectors:
            available = ", ".join(cls._detectors.keys()) or "none"
            raise ValueError(
                f"Unknown detector '{name}'. Available: {available}. "
                "Check config/models/ contents (see config/models.lock.json)."
            )
        return cls._detectors[name]

    @classmethod
    def list_detectors(cls) -> Dict[str, str]:
        """Return all registered detectors."""
        return dict(cls._detectors)


def _get_config_dir() -> str:
    """Resolve the config directory path relative to project root."""
    # model_factory.py is at backend/analysis/detection/model_factory.py
    # Go up 3 levels to reach project root, then into config/
    script_dir = os.path.dirname(os.path.abspath(__file__))  # .../detection
    analysis_dir = os.path.dirname(script_dir)               # .../analysis
    backend_dir = os.path.dirname(analysis_dir)              # .../backend
    project_root = os.path.dirname(backend_dir)              # project root
    return os.path.join(project_root, "config")


def register_default_models() -> None:
    """Register default models from config/models/ directory.

    Called once at application startup. Only registers models whose files exist on disk.
    """
    import logging
    logger = logging.getLogger(__name__)

    config_dir = _get_config_dir()

    # MobileSAM (TinyViT encoder + SAM mask decoder) — compatible pair
    mobilenanosam_dir = os.path.join(config_dir, "models", "mobilenanosam")
    enc_path = os.path.join(mobilenanosam_dir, "mobile_sam_image_encoder.onnx")
    dec_path = os.path.join(mobilenanosam_dir, "mobile_sam_mask_decoder.onnx")

    if os.path.isfile(enc_path) and os.path.isfile(dec_path):
        AIModelFactory.register_model("mobilenanosam", enc_path, dec_path)
        logger.info("[OK] MobileSAM models registered (encoder=%s, decoder=%s)", enc_path, dec_path)
    else:
        missing = []
        if not os.path.isfile(enc_path):
            missing.append("image encoder")
        if not os.path.isfile(dec_path):
            missing.append("mask decoder")
        logger.warning(
            "[WARN] MobileSAM models NOT registered — missing: %s",
            ", ".join(missing),
        )

    # Legacy NanoSAM (ResNet18 encoder) — kept for backward compatibility
    nanosam_dir = os.path.join(config_dir, "models", "nanosam")
    encoder_path = os.path.join(nanosam_dir, "resnet18_image_encoder.onnx")
    decoder_path = os.path.join(nanosam_dir, "mobile_sam_mask_decoder.onnx")

    if os.path.isfile(encoder_path) and os.path.isfile(decoder_path):
        AIModelFactory.register_model("nanosam", encoder_path, decoder_path)
        logger.info("[OK] NanoSAM models registered (encoder=%s, decoder=%s)", encoder_path, decoder_path)
    else:
        missing = []
        if not os.path.isfile(encoder_path):
            missing.append("image encoder")
        if not os.path.isfile(decoder_path):
            missing.append("mask decoder")
        logger.warning(
            "[WARN] NanoSAM models NOT registered — missing: %s",
            ", ".join(missing),
        )

    # Fallback: the API defaults to "mobilenanosam". If only the legacy nanosam
    # pair is present (e.g. Docker images exporting a single MobileSAM model,
    # where resnet18_image_encoder.onnx IS the MobileSAM tiny-ViT encoder),
    # register it under both names so requests don't fail with "unknown model".
    if "mobilenanosam" not in AIModelFactory.list_models():
        if os.path.isfile(encoder_path) and os.path.isfile(decoder_path):
            AIModelFactory.register_model("mobilenanosam", encoder_path, decoder_path)
            logger.info("[OK] 'mobilenanosam' aliased to legacy NanoSAM files")
        else:
            logger.warning(
                "[WARN] No SAM models registered — 'mobilenanosam' requests will fail. "
                "Check config/models/ contents."
            )

    # ---- Object detector (RF-DETR, Apache-2.0) ----
    # Registered even when the ONNX is absent so /ai/models can advertise the
    # slot to the UI (available=false); detection returns 503 until the weights
    # are exported/placed at this path. class_names.json (if present next to
    # the .onnx) defines the fine-tuned label space, else COCO-80.
    detectors_root = os.path.join(config_dir, "models")
    detector_layout = {
        "rfdetr": os.path.join(detectors_root, "rfdetr", "rf_detr.onnx"),
    }
    for name, path in detector_layout.items():
        # Register the slot even when weights are absent so /ai/models can
        # advertise it to the UI (available=false); detection returns 503
        # until the weights are exported/placed at this path.
        AIModelFactory.register_detector(name, path)
        if os.path.isfile(path):
            logger.info("[OK] Detector registered (%s -> %s)", name, path)
        else:
            logger.warning(
                "[WARN] Detector '%s' registered but weights are missing (%s) — "
                "export via training/scripts/6_export_onnx.py or fetch via "
                "backend/scripts/fetch_models.py", name, path,
            )


def get_detector_model_path(name: str) -> str:
    """Resolve a registered detector name to its ONNX path.

    Raises:
        ValueError: If the detector name is not registered.
    """
    return AIModelFactory.get_detector_path(name)
