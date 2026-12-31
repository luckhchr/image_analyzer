"""
ColorChecker Calibration Engine
CIEDE2000, 3D LUT builder (IDW), LUT application (trilinear)
"""

import json
import math
import uuid
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any


# ---------- CIEDE2000 ----------

def cie_de2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    """
    Calculate CIEDE2000 color difference (CIE 142-1:2001, kL = kC = kH = 1).
    lab = (L, a, b).  Reference: Sharma et al., "The CIEDE2000 Color-Difference
    Formula: Implementation Notes, Supplementary Test Data, and Mathematical
    Observations", Color Research and Application 30(1), 2005.
    """
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    # 1. C, mean C
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = (C1 + C2) / 2.0

    # 2. G factor
    C_bar_7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar_7 / (C_bar_7 + 25.0 ** 7)))

    # 3. a' , C'
    a1_p = a1 * (1.0 + G)
    a2_p = a2 * (1.0 + G)
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)
    C_bar_p = (C1_p + C2_p) / 2.0
    C_bar_p_7 = C_bar_p ** 7

    # 4. h' (normalized to [0, 2*pi))
    h1_p = math.atan2(b1, a1_p)
    h2_p = math.atan2(b2, a2_p)
    if h1_p < 0:
        h1_p += 2.0 * math.pi
    if h2_p < 0:
        h2_p += 2.0 * math.pi

    # 5. dL', dC', dh'
    dL_p = L2 - L1
    dC_p = C2_p - C1_p
    dh_diff = h2_p - h1_p
    if C1_p * C2_p == 0.0:
        dh_p = 0.0
    elif abs(dh_diff) <= math.pi:
        dh_p = dh_diff
    elif dh_diff > math.pi:
        dh_p = dh_diff - 2.0 * math.pi
    else:
        dh_p = dh_diff + 2.0 * math.pi

    # 6. Mean hue h_bar'
    if C1_p * C2_p == 0.0:
        h_bar_p = h1_p + h2_p
    elif abs(dh_diff) <= math.pi:
        h_bar_p = (h1_p + h2_p) / 2.0
    elif h1_p + h2_p < 2.0 * math.pi:
        h_bar_p = (h1_p + h2_p + 2.0 * math.pi) / 2.0
    else:
        h_bar_p = (h1_p + h2_p - 2.0 * math.pi) / 2.0

    # 7. T (30 deg = pi/6, 6 deg = pi/30, 63 deg = 7pi/20)
    T = (1.0
         - 0.17 * math.cos(h_bar_p - math.pi / 6.0)
         + 0.24 * math.cos(2.0 * h_bar_p)
         + 0.32 * math.cos(3.0 * h_bar_p + math.pi / 30.0)
         - 0.20 * math.cos(4.0 * h_bar_p - 7.0 * math.pi / 20.0))

    # 8. dtheta (phi_bar centered at 275 deg, sigma 25 deg)
    phi_bar = (math.pi / 6.0) * math.exp(
        -(((h_bar_p - 275.0 * math.pi / 180.0) / (25.0 * math.pi / 180.0)) ** 2)
    )
    RC = 2.0 * math.sqrt(C_bar_p_7 / (C_bar_p_7 + 25.0 ** 7))
    dtheta = -math.sin(2.0 * phi_bar) * RC

    # 9. Weights
    L_bar = (L1 + L2) / 2.0
    SL = 1.0 + (0.015 * (L_bar - 50.0) ** 2) / math.sqrt(20.0 + (L_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T

    # 10. dH'
    dH_p = 2.0 * math.sqrt(C1_p * C2_p) * math.sin(dh_p / 2.0)

    # 11. Final delta E (kL = kC = kH = 1)
    dL_sl = dL_p / SL
    dC_sc = dC_p / SC
    dH_sh = dH_p / SH
    return math.sqrt(dL_sl ** 2 + dC_sc ** 2 + dH_sh ** 2 + dtheta * dC_sc * dH_sh)


def delta_l_star(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    """Absolute L* difference."""
    return abs(lab2[0] - lab1[0])


# ---------- 3D LUT ----------

def build_lut_16c(measured_labs: List[Tuple[float, float, float]],
                  reference_labs: List[Tuple[float, float, float]],
                  resolution: int = 16) -> Dict[str, Any]:
    """
    Build a 3D LUT (resolution³) using IDW interpolation.
    Input: list of (measured_lab, reference_lab) pairs.
    Output: LUT as nested dict with metadata.

    The LUT stores delta LAB (reference - measured) at each node.
    Node coordinates are in normalized space [0, 1] mapped to LAB ranges:
      L: 0-100, a: -128 to 127, b: -128 to 127
    """
    L_min, L_max = 0.0, 100.0
    a_min, a_max = -128.0, 127.0
    b_min, b_max = -128.0, 127.0

    # Grid nodes in the same i(L)/j(a)/k(b) order as the scalar reference:
    # flat index = i*res*res + j*res + k (matches apply_lut's idx()).
    Li = L_min + (L_max - L_min) * np.arange(resolution) / (resolution - 1)
    Aj = a_min + (a_max - a_min) * np.arange(resolution) / (resolution - 1)
    Bk = b_min + (b_max - b_min) * np.arange(resolution) / (resolution - 1)
    nodes = np.stack(
        np.meshgrid(Li, Aj, Bk, indexing="ij"), axis=-1
    ).reshape(-1, 3)

    n_pairs = len(measured_labs)

    # For each grid node, compute delta LAB via IDW (vectorized).
    deltas = _idw_deltas(nodes, measured_labs, reference_labs, power=2.0)

    # Store as flat array with shape metadata
    lut_data = {
        "resolution": resolution,
        "shape": [resolution, resolution, resolution],
        "lab_range": {
            "L": [L_min, L_max],
            "a": [a_min, a_max],
            "b": [b_min, b_max]
        },
        "n_training_pairs": n_pairs,
        "deltas": deltas  # flat list of [dL, da, db] per node
    }

    return lut_data


def _idw_deltas(nodes: np.ndarray, measured_labs, reference_labs,
                power: float = 2.0) -> List[List[float]]:
    """Vectorized inverse-distance-weighted delta field.

    For each grid node (row of ``nodes``), returns the power-weighted mean of
    the per-pair deltas ``(reference - measured)``. A node that coincides with
    a training point (dist < 1e-12) takes that pair's delta directly, and the
    first such pair in order wins — matching the scalar reference exactly.
    With no training pairs every node is [0, 0, 0].

    Distances and the power-weighted sum (a BLAS matmul) run in NumPy —
    releasing the GIL — instead of a pure-Python node×pair loop.
    """
    n_nodes = nodes.shape[0]
    n_pairs = len(measured_labs)
    if n_pairs == 0:
        return [[0.0, 0.0, 0.0]] * n_nodes

    m = np.asarray(measured_labs, dtype=np.float64)   # (P, 3)
    r = np.asarray(reference_labs, dtype=np.float64)  # (P, 3)
    delta = r - m                                     # (P, 3)

    result = np.empty((n_nodes, 3), dtype=np.float64)
    # Chunk over nodes to bound the (block, P, 3) working array. Distances are
    # computed directly (not via the |n|²+|m|²-2n·m expansion, which loses
    # precision for near-coincident points) so an exact node/training-point
    # match yields dist == 0 and is detected exactly.
    block = 2048
    for s in range(0, n_nodes, block):
        e = min(s + block, n_nodes)
        nblk = nodes[s:e]                                 # (B, 3)
        diff = nblk[:, None, :] - m[None, :, :]           # (B, P, 3)
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)      # (B, P)
        dist = np.sqrt(dist2)
        exact = dist < 1e-12                              # (B, P)
        has_exact = exact.any(axis=1)                     # (B,)
        blk = result[s:e]

        # Exact-match nodes: the first coincident training pair's delta.
        if has_exact.any():
            first = exact.argmax(axis=1)                  # first True per row
            blk[has_exact] = delta[first[has_exact]]      # (n_exact, 3)

        # Non-exact nodes: power-weighted mean over all pairs (BLAS matmul).
        ne = ~has_exact
        if ne.any():
            w = np.zeros_like(dist)
            # Non-exact rows have every pair at dist >= 1e-12, so no div-by-zero.
            np.divide(1.0, dist ** power, out=w, where=ne[:, None])
            wsum = w @ delta                              # (B, 3)
            wtotal = w.sum(axis=1)                        # (B,)
            valid = ne & (wtotal > 0)
            blk[valid] = wsum[valid] / wtotal[valid, None]

    return result.tolist()


def apply_lut(lab: Tuple[float, float, float], lut: Dict[str, Any]) -> Tuple[float, float, float]:
    """
    Apply LUT to a single LAB value via trilinear interpolation.
    Returns corrected LAB.
    """
    resolution = lut["resolution"]
    L_min, L_max = lut["lab_range"]["L"]
    a_min, a_max = lut["lab_range"]["a"]
    b_min, b_max = lut["lab_range"]["b"]
    deltas = lut["deltas"]

    L, a, b = lab

    # Clamp to range
    L = max(L_min, min(L_max, L))
    a = max(a_min, min(a_max, a))
    b = max(b_min, min(b_max, b))

    # Map to grid indices
    i = (L - L_min) / (L_max - L_min) * (resolution - 1)
    j = (a - a_min) / (a_max - a_min) * (resolution - 1)
    k = (b - b_min) / (b_max - b_min) * (resolution - 1)

    # Trilinear interpolation
    i0, j0, k0 = int(math.floor(i)), int(math.floor(j)), int(math.floor(k))
    i1, j1, k1 = min(i0 + 1, resolution - 1), min(j0 + 1, resolution - 1), min(k0 + 1, resolution - 1)

    fi, fj, fk = i - i0, j - j0, k - k0

    def idx(ii, jj, kk):
        return ii * resolution * resolution + jj * resolution + kk

    def lerp(val0, val1, t):
        return val0 + t * (val1 - val0)

    # Interpolate at each corner
    result = [0.0, 0.0, 0.0]
    for c in range(3):
        # Interpolate along k
        v00 = lerp(deltas[idx(i0, j0, k0)][c], deltas[idx(i0, j0, k1)][c], fk)
        v01 = lerp(deltas[idx(i0, j1, k0)][c], deltas[idx(i0, j1, k1)][c], fk)
        v10 = lerp(deltas[idx(i1, j0, k0)][c], deltas[idx(i1, j0, k1)][c], fk)
        v11 = lerp(deltas[idx(i1, j1, k0)][c], deltas[idx(i1, j1, k1)][c], fk)

        # Interpolate along j
        v0 = lerp(v00, v01, fj)
        v1 = lerp(v10, v11, fj)

        # Interpolate along i
        result[c] = lerp(v0, v1, fi)

    return (L + result[0], a + result[1], b + result[2])


def apply_lut_to_image(image_bgr: np.ndarray, lut: Dict[str, Any]) -> np.ndarray:
    """
    Apply the LUT to a whole BGR image (vectorized, per pixel).

    Equivalent to running apply_lut() on every pixel's CIE LAB value:
    BGR -> CIE LAB (D65) -> trilinear delta interpolation -> corrected LAB ->
    BGR. Produces a LUT-corrected working image so that thresholding and
    evaluation can operate on corrected colors.

    Returns a uint8 BGR image with the same shape as the input.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("apply_lut_to_image expects a 3-channel BGR image")
    if image_bgr.dtype != np.uint8:
        image_bgr = np.clip(image_bgr, 0, 255).astype(np.uint8)

    resolution = int(lut["resolution"])
    L_min, L_max = lut["lab_range"]["L"]
    a_min, a_max = lut["lab_range"]["a"]
    b_min, b_max = lut["lab_range"]["b"]
    n = resolution
    deltas = np.asarray(lut["deltas"], dtype=np.float64).reshape(n, n, n, 3)

    # OpenCV LAB encoding: L in [0, 255], a/b in [0, 255] with a 128 offset
    lab_enc = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab_enc[..., 0].astype(np.float32) * (100.0 / 255.0)
    a = lab_enc[..., 1].astype(np.float32) - 128.0
    b = lab_enc[..., 2].astype(np.float32) - 128.0

    # Clamp to the LUT's training range (mirrors apply_lut)
    L = np.clip(L, L_min, L_max)
    a = np.clip(a, a_min, a_max)
    b = np.clip(b, b_min, b_max)

    i = (L - L_min) / (L_max - L_min) * (n - 1)
    j = (a - a_min) / (a_max - a_min) * (n - 1)
    k = (b - b_min) / (b_max - b_min) * (n - 1)

    i0 = np.floor(i).astype(np.int64)
    j0 = np.floor(j).astype(np.int64)
    k0 = np.floor(k).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    j1 = np.minimum(j0 + 1, n - 1)
    k1 = np.minimum(k0 + 1, n - 1)
    fi = (i - i0)
    fj = (j - j0)
    fk = (k - k0)

    def _lerp(v0: np.ndarray, v1: np.ndarray, t: np.ndarray) -> np.ndarray:
        return v0 + t * (v1 - v0)

    # Per-channel trilinear over the 8 corners (advanced indexing gathers
    # (H, W) blocks), keeping the live array count low for large images.
    def _interp_channel(plane: np.ndarray) -> np.ndarray:
        c00 = _lerp(plane[i0, j0, k0], plane[i0, j0, k1], fk)
        c01 = _lerp(plane[i0, j1, k0], plane[i0, j1, k1], fk)
        c10 = _lerp(plane[i1, j0, k0], plane[i1, j0, k1], fk)
        c11 = _lerp(plane[i1, j1, k0], plane[i1, j1, k1], fk)
        c0 = _lerp(c00, c01, fj)
        c1 = _lerp(c10, c11, fj)
        return _lerp(c0, c1, fi)

    dL = _interp_channel(deltas[..., 0])
    da = _interp_channel(deltas[..., 1])
    db = _interp_channel(deltas[..., 2])

    # Encode back to OpenCV's uint8 LAB scale (clip before rounding)
    L_corr = np.clip(L + dL, 0.0, 100.0) * (255.0 / 100.0)
    a_corr = np.clip(a + da, -128.0, 127.0) + 128.0
    b_corr = np.clip(b + db, -128.0, 127.0) + 128.0

    out = np.empty(lab_enc.shape, dtype=np.uint8)
    out[..., 0] = np.rint(L_corr)
    out[..., 1] = np.rint(a_corr)
    out[..., 2] = np.rint(b_corr)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


# ---------- Patch Extent Measurement ----------

def _empty_extent(center_x: int, center_y: int, center_rgb) -> Dict[str, Any]:
    return {
        "area_px": 0,
        "bbox": {"x": center_x, "y": center_y, "width": 0, "height": 0},
        "min_area_rect": {"width": 0, "height": 0, "angle": 0},
        "centroid": {"x": float(center_x), "y": float(center_y)},
        "center_rgb": center_rgb
    }


def _extent_in_crop(
    image: np.ndarray,
    x0: int, y0: int, x1: int, y1: int,
    center_x: int, center_y: int,
    rgb_tolerance: float,
    center_rgb,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Measure the patch extent within the crop [x0:x1, y0:y1].

    Returns ``(result, touches_edge)``. ``touches_edge`` is True when the
    color-threshold region reaches the crop boundary, meaning the crop is too
    small to contain the patch and the caller should re-run on a larger crop
    (the full image) so the result is exact. Result coordinates are in
    full-image space.
    """
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return None, False

    # dist^2 <= threshold^2: avoids a full-image float cast and a sqrt, and
    # touches only the crop. BGR -> RGB to match the reference distance space.
    c_arr = np.asarray(center_rgb, dtype=np.float32)
    crop_rgb = crop.astype(np.float32)[:, :, ::-1]
    diff = crop_rgb - c_arr
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    thresh2 = (rgb_tolerance * 255.0 * math.sqrt(3)) ** 2
    mask = (dist2 <= thresh2).astype(np.uint8)

    # Flood-fill from the center (local coords) — kept to match the original
    # region semantics exactly.
    filled = mask.copy()
    flood_mask = np.zeros((ch + 2, cw + 2), dtype=np.uint8)
    cv2.floodFill(filled, flood_mask, (center_x - x0, center_y - y0), 2,  # type: ignore[arg-type]
                  0, 0, 0)  # type: ignore[arg-type]
    combined = (filled > 0).astype(np.uint8)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    largest = max(contours, key=cv2.contourArea)
    area_px = cv2.contourArea(largest)
    bx, by, bw, bh = cv2.boundingRect(largest)
    _, (rect_w, rect_h), rect_angle = cv2.minAreaRect(largest)
    m = cv2.moments(largest)
    m00 = m.get('m00', 0)
    centroid_x = (float(m['m10'] / m00) if m00 else float(center_x)) + x0
    centroid_y = (float(m['m01'] / m00) if m00 else float(center_y)) + y0

    # If the threshold region touches the crop edge the crop may be clipping
    # the patch -> signal the caller to re-run on a larger crop.
    touches_edge = bool(
        combined[0].any() or combined[-1].any()
        or combined[:, 0].any() or combined[:, -1].any()
    )
    return (
        {
            "area_px": round(area_px, 2),
            "pixel_count": int(np.count_nonzero(combined)),
            "bbox": {"x": int(bx + x0), "y": int(by + y0), "width": int(bw), "height": int(bh)},
            "min_area_rect": {
                "width": round(float(rect_w), 2),
                "height": round(float(rect_h), 2),
                "angle": round(float(rect_angle), 2)
            },
            "centroid": {"x": round(centroid_x, 2), "y": round(centroid_y, 2)},
            "center_rgb": center_rgb
        },
        touches_edge
    )


def measure_patch_extent(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    rgb_tolerance: float = 0.05,
    max_extent_px: Optional[int] = None
) -> Dict[str, Any]:
    """
    Flood-fill from center point to measure the extent of a color patch.

    Uses Euclidean RGB distance threshold. 4-connectivity flood fill
    prevents bleeding into adjacent patches.

    ``max_extent_px`` bounds how far from the center the patch may extend. When
    given, the (float cast, distance, flood fill, contours) work is done on a
    local crop around the center instead of the full image; if the threshold
    region reaches the crop edge the measurement is redone on the full image so
    the result is exact. ``None`` (default) measures on the full image.

    Returns dict with:
      - area_px: pixel count of filled region
      - bbox: {x, y, width, height}
      - min_area_rect: {width, height, angle} (rotation-aware)
      - centroid: {x, y}
      - center_rgb: [R, G, B] of the seed pixel
    """
    h, w = image.shape[:2]
    if not (0 <= center_y < h and 0 <= center_x < w):
        return _empty_extent(center_x, center_y, [0, 0, 0])

    # Center pixel RGB (OpenCV stores BGR)
    bgr = image[center_y, center_x]
    center_rgb = [int(bgr[2]), int(bgr[1]), int(bgr[0])]

    if max_extent_px is None:
        crops: List[Tuple[int, int, int, int]] = [(0, 0, w, h)]
    else:
        m = int(max_extent_px)
        crops = [
            (max(0, center_x - m), max(0, center_y - m),
             min(w, center_x + m + 1), min(h, center_y + m + 1)),
            (0, 0, w, h),  # fallback if the crop clipped the patch
        ]

    result: Optional[Dict[str, Any]] = None
    for (x0, y0, x1, y1) in crops:
        result, touches_edge = _extent_in_crop(
            image, x0, y0, x1, y1, center_x, center_y, rgb_tolerance, center_rgb
        )
        if not touches_edge:
            break
    if result is None:
        return _empty_extent(center_x, center_y, center_rgb)
    return result


def compute_pixels_per_mm(
    patch_measurements: List[Dict[str, Any]],
    patch_size_mm: float,
    outlier_factor: float = 1.5
) -> Dict[str, Any]:
    """
    Compute pixels-per-mm conversion from patch extent measurements.

    Uses area-based approach (sqrt(area)/patch_size) which is
    rotation-invariant.  Patches whose area_px deviates more than
    `outlier_factor` times the IQR from the median are excluded
    (e.g., white patches bleeding into background, black patches
    merging with grid dividers).

    Returns dict with mean, std, per-patch values, and average rotation.
    """
    if not patch_measurements or patch_size_mm <= 0:
        return {
            "pixels_per_mm": 0.0,
            "pixels_per_mm_std": 0.0,
            "per_patch_ppm": [],
            "outlier_patches": [],
            "mean_rotation_angle": 0.0,
            "rotation_std": 0.0
        }

    # --- Outlier filtering by area_px (IQR method) ---
    areas = [m.get("area_px", 0) for m in patch_measurements]
    sorted_areas = sorted(areas)
    n = len(sorted_areas)
    if n >= 4:
        q1 = sorted_areas[n // 4]
        q3 = sorted_areas[3 * n // 4]
        iqr = q3 - q1
        lower = q1 - outlier_factor * iqr
        upper = q3 + outlier_factor * iqr
    else:
        median = sorted_areas[n // 2]
        lower = median * 0.25
        upper = median * 4.0

    pixel_counts = [m.get("pixel_count", 0) for m in patch_measurements]
    valid_indices = set()
    outlier_indices: List[int] = []
    for i, area in enumerate(areas):
        if lower <= area <= upper:
            valid_indices.add(i)
        else:
            outlier_indices.append(i)

    ppm_values: List[float] = []
    rotation_angles: List[float] = []
    all_ppm: List[float] = [0.0] * len(patch_measurements)

    for i, m in enumerate(patch_measurements):
        if i not in valid_indices:
            continue
        area = m.get("area_px", 0)
        if area > 0:
            ppm = math.sqrt(area) / patch_size_mm
            ppm_values.append(ppm)
            all_ppm[i] = ppm

        angle = m.get("min_area_rect", {}).get("angle", 0)
        rotation_angles.append(float(angle))

    if ppm_values:
        mean_ppm = sum(ppm_values) / len(ppm_values)
        variance = sum((v - mean_ppm) ** 2 for v in ppm_values) / len(ppm_values)
        std_ppm = math.sqrt(variance)
    else:
        mean_ppm = 0.0
        std_ppm = 0.0

    if rotation_angles:
        mean_angle = sum(rotation_angles) / len(rotation_angles)
        angle_var = sum((a - mean_angle) ** 2 for a in rotation_angles) / len(rotation_angles)
        angle_std = math.sqrt(angle_var)
    else:
        mean_angle = 0.0
        angle_std = 0.0

    return {
        "pixels_per_mm": round(mean_ppm, 4),
        "pixels_per_mm_std": round(std_ppm, 4),
        "per_patch_ppm": [round(v, 4) for v in all_ppm],
        "outlier_patches": [
            {"row": patch_measurements[i].get("row"), "col": patch_measurements[i].get("col"),
             "area_px": areas[i]}
            for i in outlier_indices
        ],
        "mean_rotation_angle": round(mean_angle, 2),
        "rotation_std": round(angle_std, 2)
    }


# ---------- Sampling ----------

def sample_patch_circular(image: np.ndarray, center_x: int, center_y: int,
                          radius_px: int) -> Tuple[float, float, float]:
    """
    Sample a circular region from an image and return its LAB color.
    image: BGR numpy array (OpenCV)
    Returns: (L, a, b)

    Uses the per-channel median instead of the mean so that a sample circle
    which slightly overflows the patch does not get dragged toward the
    surrounding paper/background color.
    """
    h, w = image.shape[:2]
    r = max(0, int(radius_px))
    # Draw the sample disk in a local (2r+1)² box instead of allocating and
    # scanning a full-image mask on every call: same disk pixels, O(r²) work.
    box = 2 * r + 1
    mask = np.zeros((box, box), dtype=np.uint8)
    cv2.circle(mask, (r, r), r, 255, -1)
    ly, lx = np.where(mask > 0)
    if len(lx) == 0:
        return (0.0, 0.0, 0.0)

    gx = np.asarray(center_x, dtype=np.int64) - r + lx
    gy = np.asarray(center_y, dtype=np.int64) - r + ly
    valid = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
    gx, gy = gx[valid], gy[valid]
    if len(gx) == 0:
        return (0.0, 0.0, 0.0)

    pixels = image[gy, gx]  # BGR
    pixels_rgb = pixels[:, ::-1]  # RGB

    # Per-channel median RGB (robust to edge/background contamination)
    avg_rgb = np.median(pixels_rgb, axis=0)

    # RGB to LAB via XYZ (D65)
    r, g, b = avg_rgb / 255.0

    # sRGB gamma expansion
    def linearize(c):
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    r_lin = linearize(r)
    g_lin = linearize(g)
    b_lin = linearize(b)

    # To XYZ D65
    x = r_lin * 0.4124564 + g_lin * 0.3575761 + b_lin * 0.1804375
    y = r_lin * 0.2126729 + g_lin * 0.7151522 + b_lin * 0.0721750
    z = r_lin * 0.0193339 + g_lin * 0.1191920 + b_lin * 0.9503041

    # D65 white point
    x_ref, y_ref, z_ref = 0.95047, 1.0, 1.08883

    fx = x / x_ref
    fy = y / y_ref
    fz = z / z_ref

    delta = 6 / 29
    delta3 = delta ** 3

    def f(t):
        return t ** (1 / 3) if t > delta3 else t / (3 * delta * delta) + 4 / 29

    L = (116 * f(fy)) - 16
    a = 500 * (f(fx) - f(fy))
    b_val = 200 * (f(fy) - f(fz))

    return (float(L), float(a), float(b_val))


# ---------- Report ----------

def compute_patch_report(measured_labs: List[Tuple[float, float, float]],
                         reference_labs: List[Tuple[float, float, float]],
                         patch_names: List[str]) -> List[Dict[str, Any]]:
    """Compute per-patch and mean Delta E00 / Delta L* report."""
    report = []
    for i, (m, r) in enumerate(zip(measured_labs, reference_labs)):
        de = cie_de2000(m, r)
        dl = delta_l_star(m, r)
        report.append({
            "patch_id": i + 1,
            "name": patch_names[i] if i < len(patch_names) else f"Patch {i + 1}",
            "measured_lab": m,
            "reference_lab": r,
            "delta_e00": round(de, 2),
            "delta_l_star": round(dl, 2)
        })

    mean_de = sum(p["delta_e00"] for p in report) / len(report) if report else 0
    mean_dl = sum(p["delta_l_star"] for p in report) / len(report) if report else 0
    max_de = max((p["delta_e00"] for p in report), default=0)
    max_dl = max((p["delta_l_star"] for p in report), default=0)

    return report, {
        "mean_delta_e00": round(mean_de, 2),
        "mean_delta_l_star": round(mean_dl, 2),
        "max_delta_e00": round(max_de, 2),
        "max_delta_l_star": round(max_dl, 2),
    }


# ---------- Colorchecker loader ----------

class ColorCheckerLoader:
    """Load, save, and manage colorchecker (calibration target) definitions."""

    _colorcheckers_dir = Path(__file__).parent / 'colorcheckers'
    _BUILTIN_IDS = {"classic_24", "iec60350_brown_14", "iec60350_green_43"}

    @classmethod
    def is_builtin(cls, checker_id: str) -> bool:
        """True for the chart definitions shipped with the app (not deletable)."""
        return checker_id in cls._BUILTIN_IDS

    @classmethod
    def list_types(cls) -> List[Dict[str, Any]]:
        index_file = cls._colorcheckers_dir / 'index.json'
        if not index_file.exists():
            return []
        with open(index_file, encoding='utf-8') as f:
            data = json.load(f)
        out: List[Dict[str, Any]] = []
        for entry in data.get('colorcheckers', []):
            entry = dict(entry)
            entry['builtin'] = cls.is_builtin(entry.get('id', ''))
            out.append(entry)
        return out

    @classmethod
    def load(cls, checker_id: str) -> Optional[Dict[str, Any]]:
        file = cls._colorcheckers_dir / f'{checker_id}.json'
        if not file.exists():
            return None
        with open(file, encoding='utf-8') as f:
            return json.load(f)

    @classmethod
    def save(cls, checker: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a checker definition and register it in index.json.

        Raises ValueError if the definition is invalid (missing id/rows/cols
        or no patches).
        """
        checker_id = checker.get('id')
        if not checker_id:
            raise ValueError('Target id is required')
        try:
            rows = int(checker.get('rows', 0))
            cols = int(checker.get('cols', 0))
        except (TypeError, ValueError):
            raise ValueError('rows and cols must be integers')
        if rows <= 0 or cols <= 0:
            raise ValueError('rows and cols must be positive')
        patches = checker.get('patches') or []
        if not patches:
            raise ValueError('At least one patch is required')

        full = {
            'id': checker_id,
            'name': checker.get('name') or checker_id,
            'description': checker.get('description', ''),
            'rows': rows,
            'cols': cols,
            'patch_size_mm': checker.get('patch_size_mm', 51),
            'sampling_diameter_mm': checker.get('sampling_diameter_mm', 10),
            'patches': patches,
        }

        cls._colorcheckers_dir.mkdir(parents=True, exist_ok=True)
        with open(cls._colorcheckers_dir / f'{checker_id}.json', 'w', encoding='utf-8') as f:
            json.dump(full, f, indent=2)

        index_file = cls._colorcheckers_dir / 'index.json'
        index = {'colorcheckers': []}
        if index_file.exists():
            with open(index_file, encoding='utf-8') as f:
                index = json.load(f)
        entries = [e for e in index.get('colorcheckers', []) if e.get('id') != checker_id]
        entries.append({
            'id': checker_id,
            'name': full['name'],
            'description': full['description'],
            'file': f'{checker_id}.json',
            'rows': rows,
            'cols': cols,
        })
        index['colorcheckers'] = entries
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index, f, indent=2)
        return full

    @classmethod
    def delete(cls, checker_id: str) -> bool:
        """Remove a checker file and its index entry. Returns False if not found."""
        file = cls._colorcheckers_dir / f'{checker_id}.json'
        if not file.exists():
            return False
        file.unlink()
        index_file = cls._colorcheckers_dir / 'index.json'
        if index_file.exists():
            with open(index_file, encoding='utf-8') as f:
                index = json.load(f)
            index['colorcheckers'] = [
                e for e in index.get('colorcheckers', []) if e.get('id') != checker_id
            ]
            with open(index_file, 'w', encoding='utf-8') as f:
                json.dump(index, f, indent=2)
        return True
