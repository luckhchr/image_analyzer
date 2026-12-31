#!/usr/bin/env python3
"""Step 1 — Build a COCO training set from hosted-app refined masks.

The hosted /detect/sam 'refine' + 'manual' flows return human-corrected masks to
the frontend but do NOT persist them server-side. To close the loop, the
frontend (or a small capture hook) writes a sidecar next to each upload:

    data/uploads/<uuid>.jpg
    data/uploads/<uuid>.jpg.annotation.json

Sidecar schema (bbox-only is fine; polygons make segmentation supervision):

    {
      "image_id": "<uuid>",
      "annotations": [
        {"class_name": "bread", "bbox": [x1, y1, x2, y2],
         "polygon": [[x, y], ...] | null, "source": "refine|manual|threshold"}
      ]
    }

This script scans an uploads dir (or an explicit --annotations-glob), filters to
the classes in --config, and emits a COCO JSON under the dataset root:

    <root>/annotations.json   (with images[].file_name relative to images_dir)

Images are copied into <root>/images unless --no-copy (then file_name is the
absolute source path — fine for local runs, not for publishing).

Usage:
    python training/scripts/1_export_refinements.py \
        --config training/configs/dataset.yaml \
        --uploads data/uploads [--dry-run]
"""

import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def load_class_config(path: str):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    classes = cfg.get("classes") or []
    if not classes:
        raise SystemExit(f"{path}: 'classes' must be a non-empty list")
    return cfg, classes


def bbox_from_polygon(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [x1, y1, x2 - x1, y2 - y1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--uploads", default="data/uploads")
    ap.add_argument("--annotations-glob", default="*.annotation.json")
    ap.add_argument("--no-copy", action="store_true", help="reference images in place")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg, classes = load_class_config(args.config)
    root = cfg["root"]
    class_to_id = {name: i + 1 for i, name in enumerate(classes)}  # COCO ids are 1-based
    images_dir = os.path.join(root, "images")
    if not args.no_copy and not args.dry_run:
        os.makedirs(images_dir, exist_ok=True)

    sidecars = sorted(glob.glob(os.path.join(args.uploads, args.annotations_glob)))
    if not sidecars:
        print(f"[1_export] no sidecars matched {args.uploads}/{args.annotations_glob}")
        return 1

    coco = common.empty_coco()
    coco["categories"] = [{"id": cid, "name": name} for name, cid in class_to_id.items()]
    img_by_stem = {}
    ann_id = 1
    per_class = {name: 0 for name in classes}
    skipped_class = 0

    for sidecar in sidecars:
        src_image = sidecar[: -len(".annotation.json")]
        if not os.path.isfile(src_image):
            print(f"[1_export] skip {sidecar}: image {src_image} missing")
            continue
        with open(sidecar, "r", encoding="utf-8") as f:
            data = json.load(f)
        anns = [a for a in data.get("annotations", []) if a.get("class_name") in class_to_id]
        skipped_class += len(data.get("annotations", [])) - len(anns)
        if not anns:
            continue

        # Import PIL lazily to read image dims
        from PIL import Image
        with Image.open(src_image) as im:
            w, h = im.size

        stem = os.path.basename(src_image)
        if stem not in img_by_stem:
            image_id = len(coco["images"]) + 1
            if args.no_copy:
                file_name = os.path.abspath(src_image)
            else:
                file_name = stem
                if not args.dry_run:
                    shutil.copy2(src_image, os.path.join(images_dir, stem))
            img_by_stem[stem] = image_id
            coco["images"].append({"id": image_id, "file_name": file_name, "width": w, "height": h})
        image_id = img_by_stem[stem]

        for a in anns:
            poly = a.get("polygon") or []
            rings = [[float(v) for pt in poly for v in pt]] if len(poly) >= 3 else []
            bbox = a.get("bbox")
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                bbox_xywh = [x1, y1, x2 - x1, y2 - y1]
            elif rings:
                bbox_xywh = common.bbox_from_polygons(rings)
            else:
                continue
            coco["annotations"].append(
                common.make_ann(ann_id, image_id, class_to_id[a["class_name"]], bbox_xywh, rings)
            )
            per_class[a["class_name"]] += 1
            ann_id += 1

    print(f"[1_export] images={len(coco['images'])} annotations={len(coco['annotations'])}")
    print(f"[1_export] per-class: {per_class}")
    if skipped_class:
        print(f"[1_export] NOTE dropped {skipped_class} annotations with classes not in config")

    thin = [name for name, n in per_class.items() if n < cfg.get("min_per_class", 0)]
    if thin:
        print(f"[1_export] WARNING classes below min_per_class={cfg.get('min_per_class')}: {thin}")

    out = os.path.join(root, "annotations.json")
    if args.dry_run:
        print(f"[1_export] dry-run — would write {out}")
        return 0
    common.write_coco(out, coco)
    print(f"[1_export] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
