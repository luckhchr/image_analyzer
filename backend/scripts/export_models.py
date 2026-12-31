"""Build-time export of MobileSAM ONNX models.

Used by Dockerfile.backend stage 1 (model-export). Expects the MobileSAM
repo checked out at /tmp/mobilesam-src with weights present, and writes
the exported ONNX files into /tmp/export/onnx/.
"""

import os

import torch

from mobile_sam import sam_model_registry
from mobile_sam.utils.onnx import SamOnnxModel

OUT_DIR = "/tmp/export/onnx"
CHECKPOINT = "/tmp/mobilesam-src/weights/mobile_sam.pt"


def main() -> None:
    model = sam_model_registry["vit_t"](checkpoint=CHECKPOINT)
    model.eval()

    os.makedirs(OUT_DIR, exist_ok=True)

    # Export image encoder
    encoder = model.image_encoder
    dummy_input = torch.randn(1, 3, 1024, 1024)
    torch.onnx.export(
        encoder, dummy_input, os.path.join(OUT_DIR, "resnet18_image_encoder.onnx"),
        input_names=["image"], output_names=["image_embeddings"], opset_version=17,
    )

    # Export combined prompt encoder + mask decoder (SamOnnxModel)
    onnx_model = SamOnnxModel(model=model, return_single_mask=False)
    dummy_emb = torch.randn(1, 256, 64, 64)
    dummy_pts = torch.tensor([[300.0, 300.0]], dtype=torch.float32).unsqueeze(0)
    dummy_lbls = torch.tensor([1], dtype=torch.int64).unsqueeze(0)
    dummy_mask_in = torch.zeros(1, 1, 256, 256)
    dummy_has_mask = torch.zeros(1, dtype=torch.float32)
    dummy_orig_size = torch.tensor([1024, 1024], dtype=torch.int64)

    torch.onnx.export(
        onnx_model, (dummy_emb, dummy_pts, dummy_lbls, dummy_mask_in, dummy_has_mask, dummy_orig_size),
        os.path.join(OUT_DIR, "mobile_sam_mask_decoder.onnx"),
        input_names=["image_embeddings", "point_coords", "point_labels", "mask_input", "has_mask_input", "orig_im_size"],
        output_names=["iou_predictions", "low_res_masks"],
        dynamic_axes={
            "point_coords": {0: "batch", 1: "num_points"},
            "point_labels": {0: "batch", 1: "num_points"},
        },
        opset_version=17,
    )

    print("SAM models exported successfully")


if __name__ == "__main__":
    main()
