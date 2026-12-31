"""Unit tests for the license-safe transformer detector decode paths and the
model factory detector registry. Hermetic — no ONNX weights or torch needed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from analysis.detection.transformer_detector import (
    TransformerDetector, load_class_names, load_input_size,
)
from analysis.detection.model_factory import AIModelFactory


def _bare_detector(conf=0.25, names=None):
    """A TransformerDetector without an ONNX session (decode-only)."""
    det = TransformerDetector.__new__(TransformerDetector)
    det.confidence_threshold = conf
    det.max_detections = 300
    det.class_names = names or ["cat", "dog", "bird"]
    det.input_width = 560
    det.input_height = 560
    return det


# ── HF export path: normalized cxcywh + logits ──────────────────────────────


def test_decode_hf_single_box():
    det = _bare_detector()
    # one box centred at (0.5,0.5) size 0.2x0.2 → 560px space scaled by orig (1000x800)
    pred_boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = np.array([[[5.0, -5.0, -5.0]]], dtype=np.float32)  # class 0 (cat)
    dets = det._decode_hf(pred_boxes, logits, target_sizes=None, orig_w=1000, orig_h=800)
    assert len(dets) == 1
    x1, y1, x2, y2, conf, cls = dets[0]
    assert cls == 0
    assert conf > 0.9
    # cx 0.5*1000=500, w 0.2*1000=200 → x1=400,x2=600
    assert x1 == pytest.approx(400, abs=1)
    assert x2 == pytest.approx(600, abs=1)
    assert y1 == pytest.approx(320, abs=1)
    assert y2 == pytest.approx(480, abs=1)


def test_decode_hf_below_threshold_empty():
    det = _bare_detector(conf=0.5)
    pred_boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = np.array([[[-5.0, -5.0, -5.0]]], dtype=np.float32)  # all low
    assert det._decode_hf(pred_boxes, logits, None, 1000, 800) == []


def test_decode_hf_uses_target_sizes():
    det = _bare_detector()
    pred_boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = np.array([[[-5.0, 5.0, -5.0]]], dtype=np.float32)  # class 1 (dog)
    target = np.array([[720, 1280]], dtype=np.int64)  # (h, w)
    dets = det._decode_hf(pred_boxes, logits, target_sizes=target, orig_w=999, orig_h=999)
    assert dets[0][5] == 1
    # scaled by target w/h, not orig
    assert dets[0][0] == pytest.approx(512, abs=1)  # (0.5-0.1)*1280
    assert dets[0][2] == pytest.approx(768, abs=1)  # (0.5+0.1)*1280


def test_decode_hf_logit_width_mismatch_truncates():
    det = _bare_detector(names=["a", "b"])
    pred_boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = np.array([[[5.0, -5.0, -5.0, -5.0]]], dtype=np.float32)  # 4 vs 2 names
    dets = det._decode_hf(pred_boxes, logits, None, 100, 100)
    assert dets and dets[0][5] == 0


# ── Post-processed path: [N,6] xyxy in model-input px ────────────────────────


def test_decode_combined_rescales_and_filters():
    det = _bare_detector(conf=0.3)
    # model input 560x560, orig 1120x1120 → scale 2.0 each axis
    raw = np.array([
        [10, 10, 50, 50, 0.9, 1],   # keep
        [20, 20, 60, 60, 0.1, 2],   # below conf → drop
        [50, 50, 40, 40, 0.8, 0],   # inverted box → drop
    ], dtype=np.float32)[np.newaxis]  # [1,N,6]
    dets = det._decode_combined(raw, scale_x=2.0, scale_y=2.0, orig_w=1120, orig_h=1120)
    assert len(dets) == 1
    x1, y1, x2, y2, conf, cls = dets[0]
    assert (x1, y1, x2, y2) == (20, 20, 100, 100)
    assert cls == 1 and conf == pytest.approx(0.9)


def test_decode_combined_rejects_bad_shape():
    det = _bare_detector()
    assert det._decode_combined(np.zeros((5,), np.float32), 1, 1, 10, 10) == []


# ── Prompt → class resolution (domain class list, not COCO) ─────────────────


def test_resolve_prompt_classes():
    det = _bare_detector(names=["croissant", "bread loaf", "burnt base"])
    assert det.resolve_prompt_classes("bread") == [1]         # substring in "bread loaf"
    assert det.resolve_prompt_classes("CROISSANT, burnt") == [0, 2]
    assert det.resolve_prompt_classes("nonexistent") == []
    assert det.resolve_prompt_classes("") == []


def test_class_sidecar_and_coco_fallback(tmp_path):
    model = tmp_path / "det.onnx"
    model.write_bytes(b"")  # path only; load_class_names doesn't open the onnx
    # no sidecar → COCO-80
    assert len(load_class_names(str(model))) == 80
    # sidecar present → used
    (tmp_path / "class_names.json").write_text(json.dumps(["widget", "gadget"]))
    assert load_class_names(str(model)) == ["widget", "gadget"]


# ── input_size.json sidecar (fixed graph constants behind dynamic axes) ──────


def test_input_size_sidecar_absent(tmp_path):
    model = tmp_path / "det.onnx"
    model.write_bytes(b"")
    assert load_input_size(str(model)) is None


def test_input_size_sidecar_valid(tmp_path):
    model = tmp_path / "det.onnx"
    model.write_bytes(b"")
    (tmp_path / "input_size.json").write_text(json.dumps({"height": 544, "width": 544}))
    assert load_input_size(str(model)) == {"height": 544, "width": 544}


def test_input_size_sidecar_invalid(tmp_path):
    model = tmp_path / "det.onnx"
    model.write_bytes(b"")
    # non-positive / wrong type → ignored
    (tmp_path / "input_size.json").write_text(json.dumps({"height": 0, "width": 544}))
    assert load_input_size(str(model)) is None
    (tmp_path / "input_size.json").write_text("not json")
    assert load_input_size(str(model)) is None


# ── Detector registry ────────────────────────────────────────────────────────


def test_detector_registry_roundtrip():
    AIModelFactory.register_detector("_test_det", "/tmp/_test_det.onnx")
    assert AIModelFactory.get_detector_path("_test_det") == "/tmp/_test_det.onnx"
    assert "_test_det" in AIModelFactory.list_detectors()
    with pytest.raises(ValueError):
        AIModelFactory.get_detector_path("_not_registered")
    AIModelFactory._detectors.pop("_test_det", None)
