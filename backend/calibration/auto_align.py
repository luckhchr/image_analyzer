"""
Automatic color chart detection and patch center alignment.

Finds swatch blobs in one or more photos and aligns them to the expected
row x col lattice of the selected checker types. Color- and shape-agnostic:
works for square or circular patches, dark cards or light swatch cards,
rotated charts (including 90 deg), variable patch spacing, printed text,
and for several charts within a single image or across multiple images.
"""

import itertools
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .colorchecker_calibrator import ColorCheckerLoader, cie_de2000, sample_patch_circular

logger = logging.getLogger(__name__)

MAX_DETECT_DIM = 2000
BG_DIST_THRESH = 28.0
PAPER_DIST_THRESH = 30.0
BLUR_DIST_THRESH = 34.0
MIN_ABS_AREA = 40
MIN_AREA_FRAC = 0.12
MAX_AREA_FRAC = 12.0
MIN_FILL_RATIO = 0.6
GEOM_SCORE_LIMIT = 0.30
GROUP_NEIGHBOR_FACTOR = 1.4
MERGE_GAP_FACTOR = 2.5
THETA_STEP_DEG = 5
ORI_COLOR_WEIGHT = 0.1
# Color-guided matching (reference-color search)
SEARCH_D76 = 25.0
MIN_MATCH_AREA = 500
# Lattice-fit outlier rejection: a blob whose nearest neighbour is this many
# times farther than the median nearest-neighbour distance is treated as an
# outlier (e.g. a swatch belonging to a second chart in the same frame) and
# excluded before the band split, so co-located charts don't break the fit.
OUTLIER_NN_FACTOR = 3.0
OUTLIER_MAX_REMOVE_FRAC = 0.25


def _load_image(path: str) -> Optional[np.ndarray]:
    """Load a BGR image with EXIF orientation applied (matches browser display)."""
    img = cv2.imread(path)
    if img is None:
        return None
    try:
        from PIL import Image, ImageOps

        pil = Image.open(path)
        pil = ImageOps.exif_transpose(pil)
        rgb = np.asarray(pil.convert("RGB"))
        if rgb.shape[:2] == img.shape[:2]:
            return rgb[:, :, ::-1].copy()
    except Exception:
        pass
    return img


def _image_lab(image: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 image to CIE LAB (D65) as a (h, w, 3) float32 array."""
    img = image.astype(np.float64) / 255.0
    r, g, b = img[:, :, 2], img[:, :, 1], img[:, :, 0]

    def linearize(c):
        return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)

    r, g, b = linearize(r), linearize(g), linearize(b)
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    x /= 0.95047
    z /= 1.08883
    delta = 6 / 29
    delta3 = delta ** 3

    def f(t):
        return np.where(t > delta3, t ** (1.0 / 3.0), t / (3 * delta * delta) + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    bval = 200 * (fy - fz)
    return np.stack([L, a, bval], axis=2).astype(np.float32)


def _downscale(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = max_dim / float(max(h, w))
    if scale >= 1.0:
        return image, 1.0
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return small, scale


def _estimate_background(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    b = max(2, min(h, w) // 40)
    ring = np.concatenate(
        [
            image[:b, :].reshape(-1, 3),
            image[-b:, :].reshape(-1, 3),
            image[:, :b].reshape(-1, 3),
            image[:, -b:].reshape(-1, 3),
        ]
    ).astype(np.float32)
    return np.median(ring, axis=0)


def _find_chart_region(image: np.ndarray, bg_color: np.ndarray) -> Optional[np.ndarray]:
    diff = np.linalg.norm(image.astype(np.float32) - bg_color, axis=2)
    mask = (diff > BG_DIST_THRESH).astype(np.uint8)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k15)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    min_area = max(500, 0.002 * image.shape[0] * image.shape[1])
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if not keep.any():
        return None
    return keep[labels].astype(np.uint8)


def _estimate_paper_color(image: np.ndarray, region: np.ndarray) -> Optional[np.ndarray]:
    px = image[region > 0].astype(np.float32)
    if len(px) == 0:
        return None
    q = np.clip(px, 0, 255) // 16
    flat = (q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]).astype(np.int32)
    vals, counts = np.unique(flat, return_counts=True)
    best = int(vals[int(np.argmax(counts))])
    return px[flat == best].mean(axis=0)


def _build_swatch_mask(image: np.ndarray, region: np.ndarray, paper_color: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32)
    h, w = image.shape[:2]
    sigma = max(8.0, 0.02 * max(h, w))
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    d_paper = np.linalg.norm(img - paper_color, axis=2)
    d_blur = np.linalg.norm(img - blur, axis=2)
    core = d_paper > PAPER_DIST_THRESH
    rescue = (d_paper > 0.5 * PAPER_DIST_THRESH) & (d_blur > BLUR_DIST_THRESH)
    mask = ((core | rescue) & (region > 0)).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    return mask


def _components(
    image: np.ndarray, mask: np.ndarray
) -> List[Tuple[Dict[str, float], np.ndarray]]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = image.shape[:2]
    out: List[Tuple[Dict[str, float], np.ndarray]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_ABS_AREA:
            continue
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            continue
        if area / float(bw * bh) < 0.45:
            continue
        comp = (labels == i).astype(np.uint8)
        out.append(
            (
                {
                    "x": float(centroids[i][0]),
                    "y": float(centroids[i][1]),
                    "area": float(area),
                    "w": float(bw),
                    "h": float(bh),
                },
                comp,
            )
        )
    return out


def _split_one(image: np.ndarray, comp: np.ndarray) -> List[Tuple[Dict[str, float], np.ndarray]]:
    img = image.astype(np.float32)
    px = image[comp > 0].astype(np.float32)
    q = np.clip(px, 0, 255) // 16
    flat = (q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]).astype(np.int32)
    vals, counts = np.unique(flat, return_counts=True)
    best_bin = int(vals[int(np.argmax(counts))])
    card_color = px[flat == best_bin].mean(axis=0)
    inner = ((comp > 0) & (np.linalg.norm(img - card_color, axis=2) > PAPER_DIST_THRESH)).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN, k3)
    return _components(image, inner)


def _split_giant_components(image: np.ndarray, comps: List[Tuple[Dict[str, float], np.ndarray]]) -> List[Tuple[Dict[str, float], np.ndarray]]:
    if not comps:
        return comps
    areas = [c[0]["area"] for c in comps]
    # 75th percentile: robust against many small text/noise components
    med = float(np.percentile(areas, 75))
    if med <= 0:
        return comps
    if len(comps) == 1:
        sub = _split_one(image, comps[0][1])
        return sub if len(sub) >= 2 else comps
    kept = [(info, comp) for info, comp in comps if info["area"] <= 4.0 * med]
    giants = [(info, comp) for info, comp in comps if info["area"] > 4.0 * med]
    if not giants:
        return kept
    for info, comp in giants:
        kept.extend(_split_one(image, comp))
    return kept


def _detect_blobs(image: np.ndarray, mask: np.ndarray) -> List[Dict[str, float]]:
    comps = _split_giant_components(image, _components(image, mask))
    raw = [info for info, _ in comps]
    if not raw:
        return []
    # 75th percentile: robust against many small text/noise components
    # pulling the median below the true patch area.
    med = float(np.percentile([b["area"] for b in raw], 75))
    return [b for b in raw if MIN_AREA_FRAC * med <= b["area"] <= MAX_AREA_FRAC * med]


def _detect_blobs_clusters(
    image: np.ndarray,
    paper_color: Optional[np.ndarray],
    bg_color: np.ndarray,
    k: int = 10,
) -> List[Dict[str, float]]:
    """
    Multi-cluster blob detection (fallback for near-paper swatch colors).

    Clusters the image pixels by color and extracts connected components
    from every non-paper / non-background cluster.  Each uniform swatch
    becomes its own component even when its color is close to the paper
    color (e.g. light green swatches on a white card).
    """
    h, w = image.shape[:2]
    region = np.ones((h, w), dtype=np.uint8)
    ys, xs = np.where(region > 0)
    if len(xs) < 1000:
        return []
    px = image[ys, xs].astype(np.float32)
    n = len(px)
    rng = np.random.default_rng(7)
    idx = rng.choice(n, size=min(n, 100000), replace=False)
    sample = px[idx]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.5)
    _, labels, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    centers = centers.reshape(-1, 3).astype(np.float32)

    assign = np.empty(n, dtype=np.int32)
    chunk = 200000
    for i in range(0, n, chunk):
        d = np.linalg.norm(px[i:i + chunk, None, :] - centers[None, :, :], axis=2)
        assign[i:i + chunk] = d.argmin(axis=1)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw: List[Dict[str, float]] = []
    for c in range(k):
        cc = centers[c]
        if paper_color is not None and np.linalg.norm(cc - paper_color) < 25.0:
            continue
        if np.linalg.norm(cc - bg_color) < 25.0:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        m = assign == c
        mask[ys[m], xs[m]] = 1
        if int(m.sum()) < MIN_ABS_AREA:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        raw.extend(info for info, _ in _components(image, mask))
    if not raw:
        return []

    areas = [info["area"] for info in raw]
    ref = float(np.percentile(areas, 75))
    kept = [info for info in raw if 0.08 * ref <= info["area"] <= 12.0 * ref]
    if not kept:
        return []

    med_size = float(np.sqrt(np.percentile([i["area"] for i in kept], 75)))
    out: List[Dict[str, float]] = []
    for info in sorted(kept, key=lambda i: -i["area"]):
        if all(
            math.hypot(info["x"] - o["x"], info["y"] - o["y"]) > 0.6 * med_size
            for o in out
        ):
            out.append(info)
    return out


def _color_guided_align(
    image: np.ndarray,
    lab: np.ndarray,
    target: Dict[str, Any],
    target_idx: int,
) -> Optional[Dict[str, Any]]:
    """
    Reference-color-guided alignment (fallback when geometric detection fails).

    Unions the deltaE search masks of all reference patch colors to locate
    the swatch positions (patch identity is not required), fits the grid
    lattice geometrically, then scores the chart orientation by color.
    Handles near-paper swatch colors, rotated charts, and a second chart in
    the same frame.
    """
    ref = target["ref"]
    if not ref:
        return None
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    union = np.zeros(lab.shape[:2], dtype=np.uint8)
    for rlab in ref.values():
        d76 = np.linalg.norm(lab - np.array(rlab, dtype=np.float32), axis=2)
        union |= (d76 < SEARCH_D76).astype(np.uint8)
    if int(union.sum()) < MIN_MATCH_AREA:
        return None
    union = cv2.morphologyEx(union, cv2.MORPH_OPEN, k3)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(union, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    large = [int(a) for a in areas if a >= MIN_MATCH_AREA]
    if len(large) < 4:
        return None
    a0 = float(np.median(large))
    lo, hi = 0.25 * a0, 4.0 * a0
    blobs: List[Dict[str, float]] = []
    for i in range(n - 1):
        area = int(areas[i])
        if not (lo <= area <= hi):
            continue
        blobs.append({
            "x": float(cents[i + 1][0]),
            "y": float(cents[i + 1][1]),
            "area": float(area),
            "w": float(stats[i + 1, cv2.CC_STAT_WIDTH]),
            "h": float(stats[i + 1, cv2.CC_STAT_HEIGHT]),
        })
    if len(blobs) < max(4, int(0.5 * target["expected_count"])):
        return None
    med = float(np.sqrt(np.percentile([b["area"] for b in blobs], 75)))
    groups = [list(range(len(blobs)))]
    fit = _fit_union(blobs, groups, {0}, target, med)
    if fit is None or fit["geom_score"] > GEOM_SCORE_LIMIT:
        return None
    ori_name, ori_de = _score_orientation(image, fit, target, med)
    fit["orientation"] = ori_name
    fit["orientation_delta_e"] = ori_de
    fit["final_score"] = fit["geom_score"] + ORI_COLOR_WEIGHT * ori_de
    fit["groups"] = frozenset({f"cg-{target_idx}"})
    return fit


def _kmeans1d(values: np.ndarray, k: int, iters: int = 20) -> Optional[np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < k:
        return None
    centers = np.quantile(v, [(i + 0.5) / k for i in range(k)])
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        assign = np.argmin(np.abs(v[:, None] - centers[None, :]), axis=1)
        new_centers = centers.copy()
        for i in range(k):
            sel = assign == i
            if np.any(sel):
                new_centers[i] = v[sel].mean()
        if np.allclose(new_centers, centers, atol=1e-7):
            centers = new_centers
            break
        centers = new_centers
    if len(np.unique(assign)) < k:
        return None
    return assign


def _split_bands_gaps(values: np.ndarray, k: int) -> Optional[np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return None
    if k <= 1:
        return np.zeros(n, dtype=np.int32)
    if n < k:
        return None
    order = np.argsort(v, kind="stable")
    sv = v[order]
    gaps = np.diff(sv)
    if len(gaps) < k - 1:
        return None
    ranked = np.argsort(gaps)[::-1]
    cut = sorted(int(i) for i in ranked[: k - 1])
    chosen = gaps[cut]
    rest = np.delete(gaps, cut)
    if rest.size and chosen.min() < 2.0 * rest.max():
        return None
    band_sorted = np.empty(n, dtype=np.int32)
    b = 0
    for i in range(n):
        band_sorted[i] = b
        if i in set(cut):
            b += 1
    band_ids = np.empty(n, dtype=np.int32)
    band_ids[order] = band_sorted
    return band_ids


def _band_schemes(values: np.ndarray, k: int) -> List[np.ndarray]:
    schemes: List[np.ndarray] = []
    seen = set()
    for s in (_split_bands_gaps(values, k), _kmeans1d(values, k)):
        if s is None:
            continue
        key = tuple(int(x) for x in s)
        if key in seen:
            continue
        seen.add(key)
        schemes.append(s)
    return schemes


def _poly_design(uv: np.ndarray, deg: int) -> np.ndarray:
    u = uv[:, 0]
    v = uv[:, 1]
    if deg >= 2:
        return np.column_stack([np.ones_like(u), u, v, u * u, v * v, u * v])
    return np.column_stack([np.ones_like(u), u, v])


def _best_blob_per_cell(
    row_lattice: np.ndarray,
    col_lattice: np.ndarray,
    row_id: np.ndarray,
    col_id: np.ndarray,
    areas: np.ndarray,
    cols: int,
) -> Dict[Tuple[int, int], Tuple[int, float]]:
    """Map each lattice cell to the (index, area) of its largest-area blob.

    ``row_lattice``/``col_lattice`` map a band id to its lattice position and
    ``row_id``/``col_id`` assign each blob to a band. On an area tie the
    earliest blob index wins. Vectorized: blobs are sorted by (cell, -area) and
    each cell's first occurrence is taken, instead of a Python loop over blobs.
    """
    cell_idx = (
        row_lattice[row_id].astype(np.int64) * cols
        + col_lattice[col_id].astype(np.int64)
    )
    order = np.lexsort((-areas, cell_idx))
    unique_cells, first_pos = np.unique(cell_idx[order], return_index=True)
    best_blob = order[first_pos]
    return {
        (int(c // cols), int(c % cols)): (int(i), float(areas[i]))
        for c, i in zip(unique_cells, best_blob)
    }


def _filter_outlier_blobs(blobs: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Drop isolated blobs whose nearest neighbour is far beyond the median.

    Grid swatches have a regular spacing, so their nearest-neighbour distance
    clusters around the cell pitch. A swatch from a *different* chart in the
    same frame (or a stray detection) is isolated: its nearest neighbour is
    many pitches away. Removing such outliers keeps the band split in
    ``_fit_lattice`` from being skewed when several charts share an image.
    """
    n = len(blobs)
    if n < 8:
        return blobs
    pts = np.array([[b["x"], b["y"]] for b in blobs], dtype=np.float64)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    nn = dist.min(axis=1)
    med = float(np.median(nn))
    if med <= 0:
        return blobs
    keep = nn <= OUTLIER_NN_FACTOR * med
    if int(keep.sum()) < int(round((1.0 - OUTLIER_MAX_REMOVE_FRAC) * n)):
        order = np.argsort(nn)
        keep = np.zeros(n, dtype=bool)
        keep[order[: int(round((1.0 - OUTLIER_MAX_REMOVE_FRAC) * n))]] = True
    return [b for b, k in zip(blobs, keep) if k]


def _fit_lattice(
    blobs: List[Dict[str, float]],
    rows: int,
    cols: int,
    expected_count: int,
    med_size: float,
) -> Optional[Dict[str, Any]]:
    blobs = _filter_outlier_blobs(blobs)
    n = len(blobs)
    if n < max(4, int(0.5 * expected_count)):
        return None
    pts = np.array([[b["x"], b["y"]] for b in blobs], dtype=np.float64)
    areas = np.array([b["area"] for b in blobs], dtype=np.float64)

    best: Optional[Dict[str, Any]] = None
    for theta_deg in range(0, 91, THETA_STEP_DEG):
        th = np.deg2rad(theta_deg)
        c, s = np.cos(th), np.sin(th)
        rp = pts @ np.array([[c, -s], [s, c]]).T
        row_schemes = _band_schemes(rp[:, 1], rows)
        col_schemes = _band_schemes(rp[:, 0], cols)
        if not row_schemes or not col_schemes:
            continue
        for row_id in row_schemes:
            row_centers = np.array([rp[row_id == i, 1].mean() for i in range(rows)])
            row_spread = float(np.mean([rp[row_id == i, 1].std() for i in range(rows)]))
            sep_y = float(np.mean(np.abs(np.diff(np.sort(row_centers)))))
            row_order = np.argsort(row_centers)
            row_lattice = np.empty(rows, dtype=np.int32)
            row_lattice[row_order] = np.arange(rows)
            for col_id in col_schemes:
                col_centers = np.array([rp[col_id == i, 0].mean() for i in range(cols)])
                col_spread = float(np.mean([rp[col_id == i, 0].std() for i in range(cols)]))
                sep_x = float(np.mean(np.abs(np.diff(np.sort(col_centers)))))
                if sep_y < 0.7 * med_size or sep_x < 0.7 * med_size:
                    continue
                col_order = np.argsort(col_centers)
                col_lattice = np.empty(cols, dtype=np.int32)
                col_lattice[col_order] = np.arange(cols)
                cells_theta = _best_blob_per_cell(
                    row_lattice, col_lattice, row_id, col_id, areas, cols
                )
                n_filled_theta = len(cells_theta)
                theta_score = (
                    (sep_y + sep_x)
                    - 4.0 * (row_spread + col_spread)
                    - 15.0 * max(0, expected_count - n_filled_theta)
                )
                if best is None or theta_score > best["theta_score"]:
                    best = {
                        "theta_score": theta_score,
                        "theta": theta_deg,
                        "cells": cells_theta,
                    }

    if best is None:
        return None

    cells: Dict[Tuple[int, int], int] = {cell: idx for cell, (idx, _) in best["cells"].items()}
    n_filled = len(cells)
    if n_filled < max(4, int(MIN_FILL_RATIO * expected_count)):
        return None

    centers: Dict[Tuple[int, int], Tuple[float, float]] = {
        cell: (blobs[idx]["x"], blobs[idx]["y"]) for cell, idx in cells.items()
    }
    interpolated: set = set()
    all_cells = [(lr, lc) for lr in range(rows) for lc in range(cols)]
    missing = [cell for cell in all_cells if cell not in cells]
    filled_uv = np.array([[lc, lr] for (lr, lc) in cells], dtype=np.float64)
    filled_xy = np.array([[blobs[i]["x"], blobs[i]["y"]] for i in cells.values()], dtype=np.float64)

    residual = 0.0
    if missing and len(cells) >= 6:
        deg = 2
        A = _poly_design(filled_uv, deg)
        cx, *_ = np.linalg.lstsq(A, filled_xy[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, filled_xy[:, 1], rcond=None)
        pred = np.column_stack([A @ cx, A @ cy])
        residual = float(np.sqrt(np.mean(np.sum((pred - filled_xy) ** 2, axis=1))) / med_size)
        for (lr, lc) in missing:
            d = _poly_design(np.array([[lc, lr]], dtype=np.float64), deg)
            centers[(lr, lc)] = (float((d @ cx)[0]), float((d @ cy)[0]))
            interpolated.add((lr, lc))
    elif missing and len(cells) >= 4:
        A = _poly_design(filled_uv, 1)
        cx, *_ = np.linalg.lstsq(A, filled_xy[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, filled_xy[:, 1], rcond=None)
        pred = np.column_stack([A @ cx, A @ cy])
        residual = float(np.sqrt(np.mean(np.sum((pred - filled_xy) ** 2, axis=1))) / med_size)
        for (lr, lc) in missing:
            d = _poly_design(np.array([[lc, lr]], dtype=np.float64), 1)
            centers[(lr, lc)] = (float((d @ cx)[0]), float((d @ cy)[0]))
            interpolated.add((lr, lc))

    cell_sizes = [
        min(blobs[i]["w"], blobs[i]["h"]) for i in cells.values()
    ]
    cell_size = float(np.median(cell_sizes)) if cell_sizes else med_size

    return {
        "theta": best["theta"],
        "shape": (rows, cols),
        "centers": centers,
        "interpolated": interpolated,
        "n_filled": n_filled,
        "missing_frac": len(missing) / float(len(all_cells)),
        "residual": residual,
        "cell_size": cell_size,
    }


def _orientation_transforms(shape: Tuple[int, int], rows: int, cols: int) -> List[Tuple[str, Any]]:
    a, b = shape
    r, c = rows, cols
    out: List[Tuple[str, Any]] = []
    if (a, b) == (r, c):
        out.append(("identity", lambda rr, cc: (rr, cc)))
        out.append(("rot180", lambda rr, cc: (r - 1 - rr, c - 1 - cc)))
        out.append(("flip_h", lambda rr, cc: (rr, c - 1 - cc)))
        out.append(("flip_v", lambda rr, cc: (r - 1 - rr, cc)))
    if r == c and a == b:
        out.append(("rot90_cw", lambda rr, cc: (cc, r - 1 - rr)))
        out.append(("rot90_ccw", lambda rr, cc: (c - 1 - cc, rr)))
        out.append(("rot90_cw_flip", lambda rr, cc: (cc, rr)))
        out.append(("rot90_ccw_flip", lambda rr, cc: (c - 1 - cc, r - 1 - rr)))
    elif (a, b) == (c, r):
        out.append(("rot90_cw", lambda rr, cc: (cc, r - 1 - rr)))
        out.append(("rot90_ccw", lambda rr, cc: (c - 1 - cc, rr)))
        out.append(("rot90_cw_flip", lambda rr, cc: (cc, rr)))
        out.append(("rot90_ccw_flip", lambda rr, cc: (c - 1 - cc, r - 1 - rr)))
    return out


def _score_orientation(
    image: np.ndarray,
    fit: Dict[str, Any],
    target: Dict[str, Any],
    med_size: float,
) -> Tuple[str, float]:
    ref: Dict[Tuple[int, int], Tuple[float, float, float]] = target["ref"]
    if not ref:
        return ("identity", 0.0)
    radius = max(2, int(0.3 * med_size))
    best: Optional[Tuple[str, float]] = None
    for name, t in _orientation_transforms(fit["shape"], target["rows"], target["cols"]):
        pairs: List[Tuple[np.ndarray, Tuple[float, float, float]]] = []
        for (rr, cc) in sorted(target["expected"]):
            if (rr, cc) not in ref:
                continue
            pos = t(rr, cc)
            if pos not in fit["centers"]:
                continue
            x, y = fit["centers"][pos]
            lab = sample_patch_circular(image, int(x), int(y), radius)
            pairs.append((np.asarray(lab, dtype=np.float64), ref[(rr, cc)]))
        if len(pairs) < max(3, int(0.5 * len(ref))):
            continue
        # Robust to a global color shift (lighting / white-balance / exposure):
        # remove the mean measured-minus-reference offset before comparing, so
        # the orientation is chosen by the color LAYOUT rather than the absolute
        # color match. Without this, a shifted chart (e.g. an overexposed brown
        # card) scores a high deltaE under every orientation and its fit is
        # rejected in favour of "not found".
        meas = np.array([p[0] for p in pairs], dtype=np.float64)
        refs = np.array([p[1] for p in pairs], dtype=np.float64)
        offset = (meas - refs).mean(axis=0)
        total = 0.0
        for m, r in zip(meas - offset, refs):
            total += cie_de2000(m, r)
        mean_de = total / len(pairs)
        if best is None or mean_de < best[1]:
            best = (name, mean_de)
    if best is None:
        return ("identity", 0.0)
    return best


def _initial_groups(blobs: List[Dict[str, float]], med: float) -> List[List[int]]:
    n = len(blobs)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    if n == 0:
        return []
    pts = np.array([[b["x"], b["y"]] for b in blobs], dtype=np.float64)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    thr = 1.3 * float(np.median(nearest))
    if not math.isfinite(thr) or thr <= 0:
        thr = GROUP_NEIGHBOR_FACTOR * med
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] <= thr:
                union(i, j)
    gm: Dict[int, List[int]] = {}
    for i in range(n):
        gm.setdefault(find(i), []).append(i)
    return list(gm.values())


def _groups_bbox(blobs: List[Dict[str, float]], groups: List[List[int]], union_set: set) -> Tuple[float, float, float, float]:
    idxs = [i for gi in union_set for i in groups[gi]]
    xs = [blobs[i]["x"] for i in idxs]
    ys = [blobs[i]["y"] for i in idxs]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_adjacent(
    blobs: List[Dict[str, float]],
    groups: List[List[int]],
    union_set: set,
    med: float,
) -> bool:
    ux0, uy0, ux1, uy1 = _groups_bbox(blobs, groups, union_set)
    in_union = set(i for gi in union_set for i in groups[gi])
    for i in range(len(blobs)):
        if i in in_union:
            continue
        dx = max(ux0 - blobs[i]["x"], blobs[i]["x"] - ux1, 0.0)
        dy = max(uy0 - blobs[i]["y"], blobs[i]["y"] - uy1, 0.0)
        if dx * dx + dy * dy <= (MERGE_GAP_FACTOR * med) ** 2:
            return True
    return False


def _fit_union(
    blobs: List[Dict[str, float]],
    groups: List[List[int]],
    union_set: set,
    target: Dict[str, Any],
    med: float,
) -> Optional[Dict[str, Any]]:
    idxs = [i for gi in sorted(union_set) for i in groups[gi]]
    sub = [blobs[i] for i in idxs]
    shapes: List[Tuple[int, int]] = [(target["rows"], target["cols"])]
    if target["rows"] != target["cols"]:
        shapes.append((target["cols"], target["rows"]))
    best: Optional[Dict[str, Any]] = None
    for shape in shapes:
        fit = _fit_lattice(sub, shape[0], shape[1], target["expected_count"], med)
        if fit is None:
            continue
        fit["geom_score"] = fit["residual"] + 0.5 * fit["missing_frac"]
        if best is None or fit["geom_score"] < best["geom_score"]:
            best = fit
    return best


def _group_gap(
    blobs: List[Dict[str, float]],
    groups: List[List[int]],
    union_set: set,
    g2: int,
) -> float:
    ux0, uy0, ux1, uy1 = _groups_bbox(blobs, groups, union_set)
    best = float("inf")
    for i in groups[g2]:
        dx = max(ux0 - blobs[i]["x"], blobs[i]["x"] - ux1, 0.0)
        dy = max(uy0 - blobs[i]["y"], blobs[i]["y"] - uy1, 0.0)
        d = math.hypot(dx, dy)
        if d < best:
            best = d
    return best


def _align_target_in_image(
    image_small: np.ndarray,
    blobs: List[Dict[str, float]],
    groups: List[List[int]],
    target: Dict[str, Any],
    med: float,
) -> Optional[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for g_i in range(len(groups)):
        union_set = {g_i}
        fit = _fit_union(blobs, groups, union_set, target, med)
        while len(union_set) < min(len(groups), 12):
            if not _bbox_adjacent(blobs, groups, union_set, med):
                break
            outside = [g for g in range(len(groups)) if g not in union_set]
            if not outside:
                break
            if fit is None:
                g2 = min(outside, key=lambda g: _group_gap(blobs, groups, union_set, g))
                union_set = union_set | {g2}
                fit = _fit_union(blobs, groups, union_set, target, med)
                continue
            best_g2 = None
            best_fit = None
            for g2 in outside:
                f2 = _fit_union(blobs, groups, union_set | {g2}, target, med)
                if f2 is not None and f2["geom_score"] < fit["geom_score"]:
                    if best_fit is None or f2["geom_score"] < best_fit["geom_score"]:
                        best_g2 = g2
                        best_fit = f2
            if best_g2 is None:
                break
            union_set = union_set | {best_g2}
            fit = best_fit
        if fit is not None and fit["geom_score"] <= GEOM_SCORE_LIMIT:
            ori_name, ori_de = _score_orientation(image_small, fit, target, med)
            fit = dict(fit)
            fit["orientation"] = ori_name
            fit["orientation_delta_e"] = ori_de
            fit["final_score"] = fit["geom_score"] + ORI_COLOR_WEIGHT * ori_de
            fit["groups"] = frozenset(union_set)
            candidates.append(fit)
    if not candidates:
        return None
    return min(candidates, key=lambda f: f["final_score"])


def _load_target(checker_id: str) -> Optional[Dict[str, Any]]:
    chk = ColorCheckerLoader.load(checker_id)
    if not chk:
        return None
    patches = chk.get("patches", [])
    blank = {tuple(c) for c in chk.get("blank_cells", [])}
    expected = {(p["row"], p["col"]) for p in patches} - blank
    ref = {
        (p["row"], p["col"]): tuple(p["lab"])
        for p in patches
        if "lab" in p and (p["row"], p["col"]) in expected
    }
    return {
        "checker_id": checker_id,
        "rows": int(chk.get("rows", 4)),
        "cols": int(chk.get("cols", 6)),
        "blank": blank,
        "expected": expected,
        "expected_count": len(expected),
        "ref": ref,
    }


def auto_align_images(
    image_paths: List[str],
    target_ids: List[str],
) -> Dict[str, Any]:
    """Detect the selected charts in the given photos and return aligned grid points."""
    t_start = time.time()
    targets = [t for tid in target_ids if (t := _load_target(tid)) is not None]
    if not targets:
        return {"success": False, "error": "No valid checker types selected.", "targets": []}

    images: List[np.ndarray] = []
    for p in image_paths:
        img = _load_image(p)
        if img is None:
            return {"success": False, "error": f"Failed to load image: {p}", "targets": []}
        images.append(img)

    per_image: List[Tuple[np.ndarray, float, List[Dict[str, float]], List[List[int]], float]] = []
    for img in images:
        small, scale = _downscale(img, MAX_DETECT_DIM)
        bg = _estimate_background(small)
        region = _find_chart_region(small, bg)
        if region is None:
            region = np.ones((small.shape[0], small.shape[1]), dtype=np.uint8)
        paper = _estimate_paper_color(small, region)
        blobs: List[Dict[str, float]] = []
        groups: List[List[int]] = []
        med = 0.0
        if paper is not None:
            mask = _build_swatch_mask(small, region, paper)
            blobs = _detect_blobs(small, mask)
            if blobs:
                med = float(np.sqrt(np.median([b["area"] for b in blobs])))
                groups = _initial_groups(blobs, med)
        per_image.append((small, scale, blobs, groups, med, paper, bg))

    cluster_cache: Dict[int, Tuple[List[Dict[str, float]], List[List[int]], float]] = {}
    lab_cache: Dict[int, np.ndarray] = {}

    def cluster_blobs_for(ti: int, small: np.ndarray, paper: Optional[np.ndarray],
                          bg: np.ndarray) -> Tuple[List[Dict[str, float]], List[List[int]], float]:
        if ti not in cluster_cache:
            cb = _detect_blobs_clusters(small, paper, bg)
            if cb:
                cmed = float(np.sqrt(np.percentile([b["area"] for b in cb], 75)))
                cgroups = _initial_groups(cb, cmed)
            else:
                cb, cgroups, cmed = [], [], 0.0
            cluster_cache[ti] = (cb, cgroups, cmed)
        return cluster_cache[ti]

    def color_guided_for(ti: int, small: np.ndarray, t: Dict[str, Any], t_idx: int) -> Optional[Dict[str, Any]]:
        if ti not in lab_cache:
            lab_cache[ti] = _image_lab(small)
        return _color_guided_align(small, lab_cache[ti], t, t_idx)

    options: List[List[Optional[Dict[str, Any]]]] = []
    for t_idx, t in enumerate(targets):
        opts: List[Optional[Dict[str, Any]]] = []
        for ti, (small, scale, blobs, groups, med, paper, bg) in enumerate(per_image):
            cands: List[Dict[str, Any]] = []
            if blobs:
                fit = _align_target_in_image(small, blobs, groups, t, med)
                if fit is not None:
                    cands.append(fit)
            if not cands:
                cg = color_guided_for(ti, small, t, t_idx)
                if cg is not None:
                    cands.append(cg)
                cblobs, cgroups, cmed = cluster_blobs_for(ti, small, paper, bg)
                if cblobs:
                    cf = _align_target_in_image(small, cblobs, cgroups, t, cmed)
                    if cf is not None:
                        cands.append(cf)
            for fit in cands:
                fit = dict(fit)
                fit["image_index"] = ti
                fit["scale"] = scale
                opts.append(fit)
        options.append(opts)

    best_total = None
    best_combo: Optional[List[Optional[Dict[str, Any]]]] = None
    for combo in itertools.product(*[opts + [None] for opts in options]):
        used = set()
        total = 0.0
        ok = True
        for entry in combo:
            if entry is None:
                total += 1.0
                continue
            key = (entry["image_index"], entry["groups"])
            if key in used:
                ok = False
                break
            used.add(key)
            total += entry["final_score"]
        if not ok:
            continue
        if best_total is None or total < best_total:
            best_total = total
            best_combo = combo

    results: List[Dict[str, Any]] = []
    for t, entry in zip(targets, best_combo or [None] * len(targets)):
        if entry is None:
            results.append(
                {
                    "checker_id": t["checker_id"],
                    "status": "not_found",
                    "image_index": None,
                    "grid_points": [],
                    "diagnostics": None,
                }
            )
            continue
        scale = entry["scale"]
        tmap = dict(
            _orientation_transforms(entry["shape"], t["rows"], t["cols"])
        )[entry["orientation"]]
        grid_points = []
        interpolated = []
        for (rr, cc) in sorted(t["expected"]):
            pos = tmap(rr, cc)
            if pos not in entry["centers"]:
                continue
            x, y = entry["centers"][pos]
            is_interp = pos in entry["interpolated"]
            grid_points.append(
                {
                    "row": rr,
                    "col": cc,
                    "x": round(x / scale, 2),
                    "y": round(y / scale, 2),
                    "interpolated": is_interp,
                }
            )
            if is_interp:
                interpolated.append(f"R{rr}C{cc}")
        results.append(
            {
                "checker_id": t["checker_id"],
                "status": "aligned",
                "image_index": entry["image_index"],
                "grid_points": grid_points,
                "diagnostics": {
                    "detected": entry["n_filled"],
                    "expected": t["expected_count"],
                    "interpolated": interpolated,
                    "orientation": entry["orientation"],
                    "orientation_delta_e": round(entry["orientation_delta_e"], 2),
                    "fit_residual": round(entry["residual"], 4),
                    "cell_size_px": round(entry["cell_size"] / scale, 2),
                    "theta_deg": entry["theta"],
                },
            }
        )

    return {
        "success": True,
        "targets": results,
        "diagnostics": {
            "runtime_ms": int((time.time() - t_start) * 1000),
            "image_sizes": [[int(im.shape[1]), int(im.shape[0])] for im in images],
        },
    }


def align_generic_grid(
    image_path: str,
    rows: int,
    cols: int,
) -> Dict[str, Any]:
    """Detect a single rows x cols swatch grid in an image and return aligned
    patch centers in full-resolution pixel coordinates.

    Used to draft a new calibration target from a reference photo. Unlike
    ``auto_align_images`` this needs no reference colors — it only fits the
    requested lattice to the detected swatches (blob based).
    """
    image = _load_image(image_path)
    if image is None:
        return {"success": False, "error": f"Failed to load image: {image_path}"}

    small, scale = _downscale(image, MAX_DETECT_DIM)
    bg = _estimate_background(small)
    region = _find_chart_region(small, bg)
    if region is None:
        region = np.ones((small.shape[0], small.shape[1]), dtype=np.uint8)
    paper = _estimate_paper_color(small, region)

    blobs: List[Dict[str, float]] = []
    med = 0.0
    if paper is not None:
        mask = _build_swatch_mask(small, region, paper)
        blobs = _detect_blobs(small, mask)
        if blobs:
            med = float(np.sqrt(np.median([b["area"] for b in blobs])))
    if not blobs or med <= 0:
        return {"success": False, "error": "No swatches detected in the image."}

    expected = rows * cols
    fit = _fit_lattice(blobs, rows, cols, expected, med)
    fit_shape: Tuple[int, int] = (rows, cols)
    if fit is None and rows != cols:
        # Fall back to the transposed orientation (e.g. chart rotated 90 deg).
        fit = _fit_lattice(blobs, cols, rows, expected, med)
        fit_shape = (cols, rows)
    if fit is None:
        return {
            "success": False,
            "error": "Could not fit a grid to the detected swatches.",
        }

    grid_points: List[Dict[str, Any]] = []
    interpolated: List[str] = []
    for (rr, cc) in sorted(fit["centers"].keys()):
        x, y = fit["centers"][(rr, cc)]
        is_interp = (rr, cc) in fit["interpolated"]
        grid_points.append(
            {
                "row": rr,
                "col": cc,
                "x": round(x / scale, 2),
                "y": round(y / scale, 2),
                "interpolated": is_interp,
            }
        )
        if is_interp:
            interpolated.append(f"R{rr}C{cc}")

    return {
        "success": True,
        "rows": fit_shape[0],
        "cols": fit_shape[1],
        "grid_points": grid_points,
        "diagnostics": {
            "detected": fit["n_filled"],
            "expected": expected,
            "interpolated": interpolated,
            "fit_residual": round(fit["residual"], 4),
            "cell_size_px": round(fit["cell_size"] / scale, 2),
            "theta_deg": fit["theta"],
        },
    }
