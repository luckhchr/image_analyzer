#!/usr/bin/env python3
"""
Verify AI segmentation models are in place.

In production (Docker), models are exported at build time from HuggingFace weights.
For local development, export them manually or download pre-built ONNX files.

To export SAM locally:
    pip install torch transformers safetensors onnx onnxsim --index-url https://download.pytorch.org/whl/cpu
    python3 -c "
from transformers import AutoModelForMaskGeneration
import torch, os
model = AutoModelForMaskGeneration.from_pretrained('nielsr/mobilesam')
os.makedirs('config/models/nanosam', exist_ok=True)

# Export mask decoder
enc = model.image_encoder
dec = model.mask_decoder

# Decoder export
emb = torch.randn(1, 256, 64, 64)
pts = torch.tensor([[300., 300.]], dtype=torch.float32).unsqueeze(0)
lbl = torch.tensor([1.], dtype=torch.float32).unsqueeze(0)
masks = torch.zeros(1, 1, 256, 256)
has_mask = torch.tensor([0.])

torch.onnx.export(dec, (emb, pts, lbl, masks, has_mask),
    'config/models/nanosam/mobile_sam_mask_decoder.onnx',
    input_names=['image_embeddings','point_coords','point_labels','mask_input','has_mask_input'],
    output_names=['iou_predictions','low_res_masks'], opset_version=17)

# Encoder export
img = torch.randn(1, 3, 1024, 1024)
torch.onnx.export(enc, (img,), 'config/models/nanosam/resnet18_image_encoder.onnx',
    input_names=['image'], output_names=['image_embeddings'], opset_version=17)

print('Models exported to config/models/nanosam/')
"

RF-DETR (object detection, Apache-2.0) ships as a pre-exported ONNX:
    huggingface-cli download onnx-community/rfdetr_medium-ONNX model.onnx \
        --local-dir config/models/rfdetr
    mv config/models/rfdetr/model.onnx config/models/rfdetr/rf_detr.onnx

Run this script to verify all models are ready:
    python backend/scripts/download_models.py
"""

import os
import sys


def get_project_root() -> str:
    """Resolve project root from this script's location."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(script_dir))


EXPECTED_MODELS = {
    "nanosam/resnet18_image_encoder.onnx": 10,   # min MB (MobileSAM TinyViT ~27MB)
    "nanosam/mobile_sam_mask_decoder.onnx": 10,  # min MB (~16MB)
    "rfdetr/rf_detr.onnx": 50,                   # min MB (RF-DETR medium fp32 ~121MB)
}


def check_model(models_dir: str, rel_path: str, min_mb: int) -> bool:
    full_path = os.path.join(models_dir, rel_path)
    name = os.path.basename(rel_path)

    if not os.path.isfile(full_path):
        print(f"  [MISSING] {name}")
        return False

    size_mb = os.path.getsize(full_path) / (1024 * 1024)

    # Reject HTML pages and empty files (< 1 MB)
    if size_mb < 1.0:
        print(f"  [INVALID] {name} — too small ({size_mb:.1f} MB)")
        return False

    if size_mb < min_mb:
        print(f"  [WARN] {name} — smaller than expected ({size_mb:.1f} MB, expect >{min_mb} MB)")
        return True

    # Verify it's a valid ONNX model (PyTorch exports use Protobuf, not "ONNX" magic bytes)
    try:
        import onnx
        onnx.load(full_path)
    except Exception as e:
        print(f"  [INVALID] {name} — failed to load as ONNX: {e}")
        return False

    print(f"  [OK] {name} ({size_mb:.1f} MB)")
    return True


def main():
    project_root = get_project_root()
    models_dir = os.path.join(project_root, "config", "models")

    print("=" * 60)
    print("AI Model Verification")
    print(f"Models directory: {models_dir}")
    print("=" * 60)

    sam_ok = True
    rfdetr_ok = True

    print("\n[NanoSAM / MobileSAM]:")
    for rel_path, min_mb in EXPECTED_MODELS.items():
        if rel_path.startswith("nanosam/"):
            if not check_model(models_dir, rel_path, min_mb):
                sam_ok = False

    print("\n[RF-DETR]:")
    for rel_path, min_mb in EXPECTED_MODELS.items():
        if rel_path.startswith("rfdetr/"):
            if not check_model(models_dir, rel_path, min_mb):
                rfdetr_ok = False

    print("\n" + "=" * 60)

    if sam_ok and rfdetr_ok:
        print("[SUCCESS] All models ready.")
    elif sam_ok:
        print("[PARTIAL] SAM OK, RF-DETR missing. SAM refinement works; grounded/object detection needs RF-DETR.")
        sys.exit(0)  # Non-fatal — SAM still works without RF-DETR
    else:
        print("[FAILURE] Models not ready.")
        print("\nTo export models locally, see instructions in:")
        print(f"  {os.path.abspath(__file__)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
