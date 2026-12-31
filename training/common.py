"""Shared helpers for the offline retraining workspace.

Not imported by the hosted backend; only by training/scripts/*.

License guard: the weights this workspace produces must ship under Apache-2.0.
Fine-tuning with AGPL tooling (ultralytics) can taint the resulting weights, so
the training scripts refuse to run when the `ultralytics` package is importable
unless explicitly overridden.
"""

import hashlib
import importlib.util
import json
import os
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import cv2


# ── COCO I/O ────────────────────────────────────────────────────────────────


def read_coco(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"{path} is missing required key '{key}'")
    return coco


def write_coco(path: str, coco: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f)


def empty_coco() -> dict:
    return {"images": [], "annotations": [], "categories": []}


def category_name(coco: dict, category_id: int) -> str:
    for cat in coco["categories"]:
        if cat["id"] == category_id:
            return cat["name"]
    return f"class_{category_id}"


def category_names_in_order(coco: dict) -> List[str]:
    """Category names ordered by id — matches HF label_mapping / class index."""
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    return [c["name"] for c in cats]


def iter_annotations(coco: dict) -> Iterator[Tuple[dict, dict]]:
    """Yield (image_dict, annotation_dict) pairs with image resolved."""
    by_id = {img["id"]: img for img in coco["images"]}
    for ann in coco["annotations"]:
        img = by_id.get(ann["image_id"])
        if img is not None:
            yield img, ann


# ── Geometry conversions ────────────────────────────────────────────────────


def polygons_to_mask(polygons: List[List[float]], h: int, w: int) -> np.ndarray:
    """COCO segmentation (flat [x1,y1,...] rings) → uint8 binary mask (0/255)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for ring in polygons:
        pts = np.array(ring, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask


def mask_to_polygons(mask: np.ndarray) -> List[List[float]]:
    """Binary mask (any nonzero = object) → COCO segmentation rings."""
    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        rings.append(contour.reshape(-1).astype(float).tolist())
    return rings


def bbox_from_polygons(polygons: List[List[float]]) -> Optional[List[float]]:
    """COCO [x, y, w, h] bbox from segmentation rings."""
    xs, ys = [], []
    for ring in polygons:
        pts = np.array(ring, dtype=np.float32).reshape(-1, 2)
        xs.extend(pts[:, 0].tolist())
        ys.extend(pts[:, 1].tolist())
    if not xs:
        return None
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def make_ann(ann_id: int, image_id: int, category_id: int,
             bbox_xywh: List[float], polygons: List[List[float]]) -> dict:
    x, y, w, h = bbox_xywh
    return {
        "id": ann_id, "image_id": image_id, "category_id": category_id,
        "bbox": [round(float(v), 2) for v in bbox_xywh],
        "segmentation": [p for p in polygons if p],
        "area": float(w * h), "iscrowd": 0,
    }


def split_coco(coco: dict, val_frac: float = 0.2, seed: int = 13) -> Tuple[dict, dict]:
    """Deterministic train/val split by image (annotations follow their image)."""
    rng = np.random.default_rng(seed)
    images = sorted(coco["images"], key=lambda i: i["file_name"])
    n_val = int(round(len(images) * val_frac))
    val_ids = set(int(i["id"]) for i in rng.permutation(images)[:n_val])
    out = {"train": empty_coco(), "val": empty_coco()}
    out["train"]["categories"] = list(coco["categories"])
    out["val"]["categories"] = list(coco["categories"])
    for img in images:
        out["val" if int(img["id"]) in val_ids else "train"]["images"].append(img)
    for ann in coco["annotations"]:
        out["val" if int(ann["image_id"]) in val_ids else "train"]["annotations"].append(ann)
    return out["train"], out["val"]


# ── Evaluation (COCO-style mAP, no pycocotools dependency) ─────────────────


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """101-point-interpolated AP given per-prediction TP flags (sorted by score desc)."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = tp[order]
    tps = np.cumsum(tp)
    fps = np.cumsum(1 - tp)
    recall = tps / n_gt
    precision = tps / np.maximum(tps + fps, 1e-9)
    # Right envelope, sample at 101 recall thresholds
    thresholds = np.linspace(0, 1, 101)
    ap = 0.0
    for r in thresholds:
        precs = precision[recall >= r]
        ap += float(precs.max()) if len(precs) else 0.0
    return ap / len(thresholds)


def compute_ap_metrics(gt_coco: dict, preds: List[dict],
                       thresholds: Optional[np.ndarray] = None) -> dict:
    """COCO-style AP@[.50:.95] + AP50 from GT COCO dict and prediction list.

    preds: [{image_id, category_id, score, bbox:[x,y,w,h]}, ...]
    """
    if thresholds is None:
        thresholds = np.arange(0.5, 0.96, 0.05)

    gt_by_key: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for _, ann in iter_annotations(gt_coco):
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        key = (int(ann["image_id"]), int(ann["category_id"]))
        gt_by_key.setdefault(key, []).append(np.array([x, y, x + w, y + h], dtype=np.float64))

    per_image_preds: Dict[int, List[dict]] = {}
    for p in preds:
        per_image_preds.setdefault(int(p["image_id"]), []).append(p)

    aps = []
    for thr in thresholds:
        tp_list, score_list, n_gt = [], [], 0
        keys = set(gt_by_key.keys()) | {(int(p["image_id"]), int(p["category_id"])) for p in preds}
        for key in keys:
            gts = gt_by_key.get(key, [])
            img_preds = sorted(per_image_preds.get(key[0], []),
                               key=lambda p: -p["score"])
            img_preds = [p for p in img_preds if int(p["category_id"]) == key[1]]
            n_gt += len(gts)
            matched = [False] * len(gts)
            for p in img_preds:
                x, y, w, h = p["bbox"]
                box = np.array([x, y, x + w, y + h], dtype=np.float64)
                best_iou, best_j = 0.0, -1
                for j, gt in enumerate(gts):
                    iou = box_iou_xyxy(box, gt)
                    if iou > best_iou and not matched[j]:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0:
                    matched[best_j] = True
                    tp_list.append(1)
                else:
                    tp_list.append(0)
                score_list.append(p["score"])
        aps.append(average_precision(np.array(tp_list, dtype=np.float64),
                                     np.array(score_list, dtype=np.float64), n_gt))
    aps_arr = np.array(aps, dtype=np.float64)
    valid = ~np.isnan(aps_arr)
    return {
        "AP": float(aps_arr[valid].mean()) if valid.any() else 0.0,
        "AP50": float(aps_arr[0]) if len(aps_arr) else 0.0,
        "per_threshold": {f"{t:.2f}": float(a) for t, a in zip(thresholds, aps_arr)},
    }


# ── Misc ────────────────────────────────────────────────────────────────────


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def refuse_agpl_tooling(override: bool = False) -> None:
    """Abort if the AGPL ultralytics package is importable in this env."""
    if importlib.util.find_spec("ultralytics") is not None:
        if override:
            print("[preflight] WARNING: ultralytics (AGPL-3.0) is importable — "
                  "weights produced here may carry AGPL obligations. --allow-agpl given, proceeding.")
            return
        raise SystemExit(
            "[preflight] ultralytics (AGPL-3.0) is importable in this environment.\n"
            "Fine-tuning with it can taint weights you intend to ship under Apache-2.0.\n"
            "Use a clean venv without ultralytics, or pass --allow-agpl if you have a\n"
            "commercial Ultralytics license and know what you are doing."
        )
