#!/usr/bin/env python3
"""Step 2 — SAM-assisted pre-labeling (SAM-in-the-loop, ~5x faster annotation).

For every image in the dataset that already has bounding boxes, prompt the
shipped MobileSAM ONNX (the SAME model the hosted app uses) to produce a mask
and convert it to a COCO polygon. A human then only has to *correct* outlines in
CVAT / Label Studio instead of drawing them from scratch.

Reuses the backend's OnnxSegmenter via sys.path so pre-labels match production
bit-for-bit.

Usage:
    python training/scripts/2_prelabel_sam.py \
        --config training/configs/dataset.yaml \
        --encoder config/models/mobilenanosam/mobile_sam_image_encoder.onnx \
        --decoder config/models/mobilenanosam/mobile_sam_mask_decoder.onnx \
        [--only-bboxes]     # leave annotations with polygons untouched

Writes <root>/annotations.prelabel.json (does not overwrite annotations.json).
"""

import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))               # training/  (common.py)
sys.path.insert(0, os.path.join(_HERE, "..", "..", "backend"))  # backend/ (segmenter)
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--only-bboxes", action="store_true")
    ap.add_argument("--input", default=None, help="annotations.json (default <root>/annotations.json)")
    args = ap.parse_args()

    import yaml
    from analysis.detection.nanosam_detector import NanoSAMDetector

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg["root"]
    images_dir = os.path.join(root, "images")
    in_path = args.input or os.path.join(root, "annotations.json")
    coco = common.read_coco(in_path)

    segmenter = NanoSAMDetector(encoder_path=args.encoder, decoder_path=args.decoder,
                                min_area=64, max_area=1e9, mask_threshold=0.0)

    by_id = {img["id"]: img for img in coco["images"]}
    prelabelled = 0
    for ann in coco["annotations"]:
        if args.only_bboxes and ann.get("segmentation"):
            continue
        img = by_id.get(ann["image_id"])
        if img is None:
            continue
        path = img["file_name"] if os.path.isabs(img["file_name"]) else os.path.join(images_dir, img["file_name"])
        image = cv2.imread(path)
        if image is None:
            print(f"[2_prelabel] skip unreadable {path}")
            continue
        x, y, w, h = ann["bbox"]
        bbox = (int(x), int(y), int(x + w), int(y + h))
        out = segmenter.detect_from_bboxes(image, [bbox])
        if not out.detections:
            continue
        rings = common.mask_to_polygons(_contour_mask(out.detections[0].contour, image.shape[:2]))
        if rings:
            ann["segmentation"] = rings
            ann["_prelabel"] = "mobiledit_sam"
            prelabelled += 1

    out_path = os.path.join(root, "annotations.prelabel.json")
    common.write_coco(out_path, coco)
    print(f"[2_prelabel] pre-labelled {prelabelled} boxes -> {out_path}")
    print("[2_prelabel] import this into CVAT/Label Studio, correct outlines, then re-export COCO")
    return 0


def _contour_mask(contour: np.ndarray, shape) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask


if __name__ == "__main__":
    raise SystemExit(main())
