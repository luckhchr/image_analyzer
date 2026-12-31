"""Shared pieces for HF-transformers detection fine-tuning (RF-DETR).

Both models expose the same COCO-style detection interface in transformers:
  * image processor: images -> pixel_values (resize + ImageNet norm)
  * model: pixel_values, labels=[{class_labels, boxes(cxcywh normalized)}] -> loss
  * post_process_object_detection(outputs, threshold, target_sizes) -> per-image
    {scores, labels, boxes(xyxy in input px)}

So one dataset + one evaluation path works for both; the wrapper scripts only
pick the model class. Runs on CUDA if present, else CPU (slow).

Not imported by the backend. torch/transformers are imported lazily inside
functions so importing this module on the CPU-only backend box is harmless.
"""

import os


def make_dataset(image_list, ann_by_image, processor, image_base_dir):
    """Return a torch Dataset yielding {pixel_values, label} for HF detection.

    image_list: list of COCO image dicts (each must carry 'id')
    ann_by_image: dict image_id -> [ann dicts]
    """
    import torch
    from torch.utils.data import Dataset
    from PIL import Image

    class CocoDetection(Dataset):
        def __init__(self):
            self.items = image_list

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            img = self.items[idx]
            path = img["file_name"]
            if not os.path.isabs(path):
                path = os.path.join(image_base_dir, path)
            pil = Image.open(path).convert("RGB")
            w, h = pil.size
            cls, boxes = [], []
            for ann in ann_by_image.get(img["id"], []):
                x, y, bw, bh = ann["bbox"]
                # COCO category ids are 1-based; HF labels are 0-based.
                cls.append(int(ann["category_id"]) - 1)
                boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            encoded = processor(images=pil, return_tensors="pt")
            pixel_values = encoded["pixel_values"].squeeze(0)
            label = {
                "class_labels": torch.tensor(cls, dtype=torch.long),
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "orig_size": torch.tensor([h, w]),
                "size": torch.tensor([pixel_values.shape[-2], pixel_values.shape[-1]]),
                "image_id": torch.tensor([int(img["id"])]),
            }
            return {"pixel_values": pixel_values, "label": label}

    return CocoDetection()


def collate(batch):
    import torch
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = [b["label"] for b in batch]
    return {"pixel_values": pixel_values, "labels": labels}


def evaluate(model, processor, dataset, device, threshold=0.3):
    """Return a list of COCO-style prediction dicts over a (val) dataset."""
    import torch
    model.eval()
    preds = []
    with torch.no_grad():
        for item in dataset:
            pv = item["pixel_values"].unsqueeze(0).to(device)
            out = model(pixel_values=pv)
            res = model.post_process_object_detection(
                out, threshold=threshold,
                target_sizes=torch.tensor([[pv.shape[-2], pv.shape[-1]]]),
            )[0]
            label = item["label"]
            image_id = int(label["image_id"].item())
            oh, ow = label["orig_size"].tolist()
            ih, iw = pv.shape[-2], pv.shape[-1]
            for box, score, lbl in zip(res["boxes"], res["scores"], res["labels"]):
                x1, y1, x2, y2 = box.tolist()
                x1, x2 = x1 / iw * ow, x2 / iw * ow
                y1, y2 = y1 / ih * oh, y2 / ih * oh
                preds.append({
                    "image_id": image_id, "category_id": int(lbl) + 1, "score": float(score),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                })
    model.train()
    return preds


def train(model, processor, train_ds, val_ds, val_gt_coco, device, out_dir,
          epochs=50, batch_size=4, lr=1e-4, weight_decay=1e-4, warmup=500, workers=4):
    """Minimal detection fine-tuning loop with COCO AP logging + best-checkpoint.

    val_gt_coco: COCO dict for the val split (same image ids as val_ds), used to
    score AP each epoch; the best state_dict is saved to <out_dir>/best.pt.
    """
    import math
    import torch
    from torch.utils.data import DataLoader
    import common

    model.to(device).train()

    def is_backbone(name):
        return name.startswith("model.") and ".encoder" not in name

    head_params = [p for n, p in model.named_parameters() if not is_backbone(n)]
    backbone_params = [p for n, p in model.named_parameters() if is_backbone(n)]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.1},
        {"params": head_params, "lr": lr},
    ], weight_decay=weight_decay)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        collate_fn=collate, num_workers=workers, drop_last=True)
    steps_per_epoch = max(1, len(loader))
    total_steps = steps_per_epoch * epochs

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    os.makedirs(out_dir, exist_ok=True)
    best_ap = -1.0
    for epoch in range(epochs):
        epoch_loss, n = 0.0, 0
        for batch in loader:
            pv = batch["pixel_values"].to(device)
            labels = [{k: v.to(device) for k, v in lb.items() if torch.is_tensor(v)}
                      for lb in batch["labels"]]
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                out = model(pixel_values=pv, labels=labels)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item()); n += 1
        msg = f"[finetune] epoch {epoch+1}/{epochs} loss={epoch_loss / max(1, n):.4f}"

        torch.save({"model_state": model.state_dict(), "epoch": epoch + 1},
                   os.path.join(out_dir, "last.pt"))
        if val_gt_coco is not None and val_ds is not None and len(val_ds):
            preds = evaluate(model, processor, val_ds, device)
            metrics = common.compute_ap_metrics(val_gt_coco, preds)
            msg += f" AP={metrics['AP']:.3f} AP50={metrics['AP50']:.3f}"
            if metrics["AP"] > best_ap:
                best_ap = metrics["AP"]
                torch.save({"model_state": model.state_dict(), "epoch": epoch + 1,
                            "ap": best_ap}, os.path.join(out_dir, "best.pt"))
                msg += " *saved best.pt*"
        print(msg)
    return out_dir
