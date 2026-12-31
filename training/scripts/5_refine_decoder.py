#!/usr/bin/env python3
"""Step 5 — Fine-tune the MobileSAM mask DECODER only (encoder stays frozen).

The 28 MB image encoder ships in the hosted image and rarely needs to change.
When refined masks systematically miss the object edge (thin / small / boundary
ambiguity), fine-tuning the decoder (and its prompt encoder) closes that gap
while the exported encoder ONNX remains byte-identical — so the Docker SAM side
is untouched and only mobile_sam_mask_decoder.onnx is swapped.

Uses the Apache-2.0 mobile_sam package (pip install -e /path/to/MobileSAM). No
ultralytics. Prompting uses the GT bounding box (label 2 / 3 corners) — exactly
the prompt the hosted 'refine' flow uses, so training matches production.

Usage:
    python training/scripts/5_refine_decoder.py \
        --config training/configs/dataset.yaml \
        --mobilesam-src /path/to/MobileSAM \
        --checkpoint /path/to/MobileSAM/weights/mobile_sam.pt \
        --epochs 20 --val-frac 0.2

Outputs <root>/exports/sam_decoder/model.pt (best val Dice). Feed to 6_export_onnx.py.
"""

import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import common  # noqa: E402


def _dice_loss(logits, target, smooth=1.0):
    import torch
    prob = torch.sigmoid(logits)
    p = prob.flatten(1)
    t = target.flatten(1).float()
    inter = (p * t).sum(-1)
    return (1 - (2 * inter + smooth) / (p.sum(-1) + t.sum(-1) + smooth)).mean()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mobilesam-src", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--allow-agpl", action="store_true")
    args = ap.parse_args()

    common.refuse_agpl_tooling(args.allow_agpl)

    import torch
    import yaml
    sys.path.insert(0, args.mobilesam_src)
    from mobile_sam import sam_model_registry, SamPredictor

    cfg = yaml.safe_load(open(args.config))
    root = cfg["root"]
    images_dir = os.path.join(root, "images")
    coco = common.read_coco(os.path.join(root, "annotations.json"))
    train_coco, val_coco = common.split_coco(coco, cfg.get("val_frac", 0.2), cfg.get("seed", 13))

    sam = sam_model_registry["vit_t"](checkpoint=args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sam.to(device)
    predictor = SamPredictor(sam)

    for p in sam.image_encoder.parameters():
        p.requires_grad_(False)
    trainable = [p for n, p in sam.named_parameters()
                 if p.requires_grad and not n.startswith("image_encoder.")]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    def run_split(split, train):
        imgs = {im["id"]: im for im in split["images"]}
        ann_by = {}
        for a in split["annotations"]:
            if a.get("segmentation"):
                ann_by.setdefault(a["image_id"], []).append(a)
        vals = []
        for iid, anns in ann_by.items():
            img = imgs[iid]
            path = img["file_name"] if os.path.isabs(img["file_name"]) else os.path.join(images_dir, img["file_name"])
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            predictor.set_image(rgb)
            features = predictor.features  # (1, 256, 64, 64) already normalized
            if train:
                features = features.detach()
            for a in anns:
                x, y, w, h = a["bbox"]
                pts = torch.tensor([[[x, y], [x + w, y + h]]], dtype=torch.float32, device=device)
                lbl = torch.tensor([[2, 3]], dtype=torch.long, device=device)
                gt = torch.from_numpy(
                    common.polygons_to_mask(a["segmentation"], img["height"], img["width"]) > 0
                ).to(device)
                sparse, dense = sam.prompt_encoder(points=pts, boxes=None, mask_input=None)
                low_res, _ = sam.mask_decoder(
                    image_embeddings=features,
                    image_pe=sam.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse,
                    dense_prompt_embeddings=dense,
                    multimask_output=False,
                )
                up = torch.nn.functional.interpolate(low_res, size=gt.shape[-2:], mode="bilinear", align_corners=False)
                logits = up[:, 0]
                if train:
                    loss = _dice_loss(logits, gt.unsqueeze(0))
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    vals.append(float(loss.item()))
                else:
                    prob = (torch.sigmoid(logits[0]) > 0.5).cpu().numpy()
                    gt_np = gt.cpu().numpy()
                    inter = np.logical_and(prob, gt_np).sum()
                    union = np.logical_or(prob, gt_np).sum()
                    vals.append(float(inter / union) if union else 0.0)
        return float(np.mean(vals)) if vals else float("nan")

    out = os.path.join(root, "exports", "sam_decoder")
    os.makedirs(out, exist_ok=True)
    best_iou = -1.0
    for epoch in range(args.epochs):
        sam.train()
        tr = run_split(train_coco, train=True)
        sam.eval()
        with torch.no_grad():
            vi = run_split(val_coco, train=False)
        print(f"[5_decoder] epoch {epoch+1}/{args.epochs} train_dice={tr:.4f} val_mask_iou={vi:.4f}")
        torch.save(sam.state_dict(), os.path.join(out, "last.pt"))
        if not np.isnan(vi) and vi > best_iou:
            best_iou = vi
            torch.save(sam.state_dict(), os.path.join(out, "model.pt"))
            print(f"[5_decoder]  *saved model.pt (val IoU {vi:.4f})*")
    print(f"[5_decoder] wrote {out}/model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
