#!/usr/bin/env python3
"""Step 4b — Fine-tune RF-DETR (Apache-2.0) on the custom COCO set.

RF-DETR (roboflow/rf-detr, Apache-2.0) is a transformer detector with good
small-object accuracy and NMS-free inference. Runs via
HuggingFace `RFDetrForObjectDetection` (no ultralytics).

For zero/few-shot text-prompt experiments skip fine-tuning entirely and use the
pretrained checkpoint with --base roboflow/rf-detr-large (AP baseline on your
classes will be COCO-level, but it is a valid interim grounding path).

Usage:
    python training/scripts/5_finetune_rfdetr.py \
        --config training/configs/dataset.yaml \
        --base roboflow/rf-detr-medium \
        --epochs 60 --batch 4 --lr 2.5e-5

Outputs <root>/exports/rfdetr/best.pt + last.pt.
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import common  # noqa: E402
import finetune_lib  # noqa: E402

DEFAULT_BASE = "roboflow/rf-detr-medium"  # Apache-2.0 checkpoints on HF


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE, help="HF model id or local dir")
    ap.add_argument("--allow-agpl", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    common.refuse_agpl_tooling(args.allow_agpl)

    import torch
    import yaml
    from transformers import RFDetrForObjectDetection, RFDetrImageProcessor

    cfg = yaml.safe_load(open(args.config))
    classes = cfg["classes"]
    root = cfg["root"]
    images_dir = os.path.join(root, "images")
    coco = common.read_coco(os.path.join(root, "annotations.json"))
    train_coco, val_coco = common.split_coco(coco, cfg.get("val_frac", 0.2), cfg.get("seed", 13))

    name_to_label = {name: i for i, name in enumerate(classes)}
    coco_to_label = {c["id"]: name_to_label.get(c["name"]) for c in coco["categories"]}
    for split in (train_coco, val_coco):
        split["annotations"] = [a for a in split["annotations"] if coco_to_label.get(a["category_id"]) is not None]
        for a in split["annotations"]:
            a["category_id"] = coco_to_label[a["category_id"]] + 1  # COCO 1-based for eval

    def by_image(c):
        d = {}
        for a in c["annotations"]:
            d.setdefault(a["image_id"], []).append(a)
        return d

    processor = RFDetrImageProcessor.from_pretrained(args.base)
    train_ds = finetune_lib.make_dataset(train_coco["images"], by_image(train_coco), processor, images_dir)
    val_ds = finetune_lib.make_dataset(val_coco["images"], by_image(val_coco), processor, images_dir)

    id2label = {i: name for i, name in enumerate(classes)}
    model = RFDetrForObjectDetection.from_pretrained(
        args.base, num_labels=len(classes),
        id2label=id2label, label2id={v: k for k, v in id2label.items()},
        ignore_mismatched_sizes=True,
    )
    model.config.num_labels = len(classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[5_rfdetr] base={args.base} device={device} classes={len(classes)} "
          f"train={len(train_ds)} val={len(val_ds)}")

    out = args.out or os.path.join(root, "exports", "rfdetr")
    finetune_lib.train(model, processor, train_ds, val_ds, val_coco, device, out,
                       epochs=args.epochs, batch_size=args.batch, lr=args.lr,
                       workers=args.workers)
    print(f"[5_rfdetr] done — feed {out}/best.pt to 6_export_onnx.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
