#!/usr/bin/env python3
"""Step 3 — Baseline / regression evaluation on the golden set (pure numpy mAP).

Runs one or more detectors over a COCO val split and reports COCO-style
AP@[.50:.95] + AP50. Use it BEFORE shipping new weights and AFTER every
retrain — a new weight must beat a stored baseline before it ships.

Detectors:
   --rfdetr   <path.onnx>         Apache RF-DETR export
   (repeatable to compare side-by-side)

Usage:
    python training/scripts/3_baseline_eval.py \
        --config training/configs/dataset.yaml \
        --rfdetr training/exports/rfdetr.onnx
"""

import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "backend"))
import common  # noqa: E402


def run_detector(detect_fn, coco, images_dir, images, conf):
    """detect_fn(image, class_ids=None) -> [(x1,y1,x2,y2,conf,cls)]."""
    preds = []
    for img in images:
        path = img["file_name"] if os.path.isabs(img["file_name"]) else os.path.join(images_dir, img["file_name"])
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        for x1, y1, x2, y2, c, cls in detect_fn(bgr):
            if c < conf:
                continue
            preds.append({"image_id": img["id"], "category_id": cls, "score": float(c),
                          "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return preds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", default=None, help="annotations.json (default <root>/annotations.json)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--rfdetr", action="append", default=[])
    ap.add_argument("--class-map", default=None,
                    help="JSON {model_class_id: coco_category_id} when a COCO-pretrained "
                         "detector is scored against a custom label space")
    args = ap.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg["root"]
    images_dir = os.path.join(root, "images")
    coco = common.read_coco(args.input or os.path.join(root, "annotations.json"))
    _, val = common.split_coco(coco, cfg.get("val_frac", args.val_frac), cfg.get("seed", 13))
    if not val["images"]:
        print("[3_eval] empty val split")
        return 1

    class_map = None
    if args.class_map:
        import json
        class_map = {int(k): int(v) for k, v in json.load(open(args.class_map)).items()}

    from analysis.detection.transformer_detector import TransformerDetector

    runs = []
    for path in args.rfdetr:
        det = TransformerDetector(model_path=path, confidence_threshold=args.conf)
        runs.append(("rfdetr", path, det.detect))

    if not runs:
        print("[3_eval] give at least one --rfdetr model")
        return 1

    print(f"[3_eval] val images={len(val['images'])} val annotations={len(val['annotations'])} conf={args.conf}")
    results = {}
    for kind, path, fn in runs:
        preds = run_detector(fn, val, images_dir, val["images"], args.conf)
        if class_map:
            for p in preds:
                p["category_id"] = class_map.get(p["category_id"], p["category_id"])
        metrics = common.compute_ap_metrics(val, preds)
        results[f"{kind}:{os.path.basename(path)}"] = metrics
        print(f"[3_eval] {kind:7s} {os.path.basename(path):24s} AP={metrics['AP']:.3f} AP50={metrics['AP50']:.3f} ({len(preds)} preds)")

    out = os.path.join(root, "eval_results.json")
    import json
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[3_eval] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
