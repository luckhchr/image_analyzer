"""
Server-side measurement verification.

Recomputes per-segment color measurements (avg_lab, avg_hsl, area,
classification) from the stored source image plus the segment geometry sent by
the client. This guarantees that every reported measurement corresponds to real
pixels of the stored image: the client decides WHERE to sample (segment / ROI
geometry — user-defined input by design, e.g. manual ROIs), but cannot fabricate
the measured VALUES.

The sampling pipeline mirrors frontend/src/utils/evaluation.ts
(calculateSegmentStats / calculatePolygonSegmentStats) and
frontend/src/utils/color.ts (rgbToLab / rgbToHsl) so values stay consistent
with the live preview.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from calibration.lut_manager import get_lut_manager
from calibration.colorchecker_calibrator import apply_lut
from config.classification_manager import get_classification_manager
from common.security import AllowedPathValidator, get_uploads_dir


class MeasurementError(Exception):
    """Raised when client-supplied measurement data is invalid or unverifiable."""


# Display settings accepted in the measurement block (for server-side image
# rendering). Values rendered always come from verified measurements.
LABEL_VARIABLES = {"L*", "a*", "b*", "C", "h\u00b0", "R", "G", "B", "S", "H", "Shade"}
LABEL_OVERLAY_MODES = {"avg_rgb", "classification"}


# ── Rounding parity with JS Math.round (floor(x + 0.5)) ──────────


def _round_js(v: float) -> int:
    return int(math.floor(v + 0.5))


def _round_js1(v: float) -> float:
    return math.floor(v * 10 + 0.5) / 10


# ── Color transforms (mirror frontend/src/utils/color.ts) ────────


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB (HxWx3 uint8) -> CIELAB (D65). Returns (N, 3) [L, a, b]."""
    c = rgb.reshape(-1, 3).astype(np.float64) / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    fx = x / 0.95047
    fy = y
    fz = z / 1.08883
    delta = 6 / 29
    delta3 = delta * delta * delta
    fx = np.where(fx > delta3, np.power(fx, 1 / 3), fx / (3 * delta * delta) + 4 / 29)
    fy = np.where(fy > delta3, np.power(fy, 1 / 3), fy / (3 * delta * delta) + 4 / 29)
    fz = np.where(fz > delta3, np.power(fz, 1 / 3), fz / (3 * delta * delta) + 4 / 29)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b_val = 200 * (fy - fz)
    return np.stack([L, a, b_val], axis=1)


def _srgb_to_hsl(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB (HxWx3 uint8) -> HSL. Returns (N, 3) [h 0-360, s 0-100, l 0-100].

    Mirrors the client, which rounds per-pixel (h/s/l to integers) BEFORE averaging.
    """
    c = rgb.reshape(-1, 3).astype(np.float64) / 255.0
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx = np.max(c, axis=1)
    mn = np.min(c, axis=1)
    d = mx - mn
    l = (mx + mn) / 2

    s = np.zeros_like(l)
    nz = d != 0
    s[nz] = np.where(l[nz] > 0.5, d[nz] / (2 - mx[nz] - mn[nz]), d[nz] / (mx[nz] + mn[nz]))

    # Client switch(max) semantics: first matching branch wins (r, then g, then b);
    # achromatic pixels (d == 0) keep h = s = 0.
    h = np.zeros_like(l)
    mask_r = nz & (mx == r)
    if mask_r.any():
        i = np.where(mask_r)[0]
        h[i] = ((g[i] - b[i]) / d[i] + np.where(g[i] < b[i], 6, 0)) / 6
    mask_g = nz & ~mask_r & (mx == g)
    if mask_g.any():
        i = np.where(mask_g)[0]
        h[i] = ((b[i] - r[i]) / d[i] + 2) / 6
    mask_b = nz & ~mask_r & ~mask_g
    if mask_b.any():
        i = np.where(mask_b)[0]
        h[i] = ((r[i] - g[i]) / d[i] + 4) / 6

    # Per-pixel rounding (client parity), then returned un-averaged
    h = np.floor(h * 360 + 0.5)
    s = np.floor(s * 100 + 0.5)
    l = np.floor(l * 100 + 0.5)
    return np.stack([h, s, l], axis=1)


# ── Geometry (mirror frontend/src/utils/geometry.ts) ─────────────


def _points_in_polygon(points: np.ndarray, polygon: Sequence[Sequence[float]]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon (identical to the client algorithm)."""
    if len(polygon) < 3 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    px, py = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(polygon)
    j = n - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n):
            xi, yi = polygon[i][0], polygon[i][1]
            xj, yj = polygon[j][0], polygon[j][1]
            cond1 = (yi > py) != (yj > py)
            cond2 = px < (xj - xi) * (py - yi) / (yj - yi) + xi
            inside ^= (cond1 & cond2)
            j = i
    return inside


def _polygon_area(polygon: Sequence[Sequence[float]]) -> float:
    area = 0.0
    n = len(polygon)
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) / 2


def _scale_points(points: Optional[Sequence[Sequence[float]]], scale: float) -> Optional[List[List[float]]]:
    if not points:
        return None
    return [[float(p[0]) * scale, float(p[1]) * scale] for p in points]


# ── Condition evaluator (port of frontend classification/evalCondition.ts) ──

_VAR_ALIASES = {
    "L*": "L_star", "a*": "a_star", "b*": "b_star",
    "lab_l": "lab_l", "lab_a": "lab_a", "lab_b": "lab_b",
    "ch_c": "ch_c", "ch_h": "ch_h",
    "rgb_r": "rgb_r", "rgb_g": "rgb_g", "rgb_b": "rgb_b",
}

_PREC = {
    "||": 1, "&&": 2,
    "<": 3, ">": 3, "<=": 3, ">=": 3, "==": 3, "!=": 3,
    "+": 4, "-": 4,
    "*": 5, "/": 5,
}


def _tokenize_expr(input_: str) -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    i, n = 0, len(input_)
    while i < n:
        ch = input_[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and input_[i + 1].isdigit()):
            num = ""
            while i < n and (input_[i].isdigit() or input_[i] == "."):
                num += input_[i]
                i += 1
            out.append(("NUM", float(num)))
            continue
        two = input_[i:i + 2]
        if two in ("==", "!=", "<=", ">=", "&&", "||"):
            out.append((two, None))
            i += 2
            continue
        if ch in "<>+-*/()":
            out.append((ch, None))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            ident = ""
            while i < n and (input_[i].isalnum() or input_[i] == "_"):
                ident += input_[i]
                i += 1
            if i < n and input_[i] == "*" and len(ident) == 1:
                ident += "*"
                i += 1
            out.append(("ID", ident))
            continue
        raise MeasurementError(f"Classification condition: unexpected character '{ch}'")
    return out


def _eval_condition(expression: str, variables: Dict[str, float]) -> bool:
    """Evaluate a rule condition string (Pratt parser, whitelist-only variables)."""
    try:
        tokens = _tokenize_expr(expression)
        if not tokens:
            return False
        pos = [0]

        def peek():
            return tokens[pos[0]] if pos[0] < len(tokens) else ("EOF", None)

        def parse_expr(min_prec: int) -> float:
            left = parse_primary()
            while True:
                ttype, _ = peek()
                if ttype not in _PREC:
                    break
                prec = _PREC[ttype]
                if prec < min_prec:
                    break
                if ttype == "&&" and left == 0:
                    pos[0] += 1
                    parse_expr(prec + 1)
                    continue
                if ttype == "||" and left != 0:
                    pos[0] += 1
                    parse_expr(prec + 1)
                    continue
                pos[0] += 1
                right = parse_expr(prec + 1)
                left = _apply_op(ttype, left, right)
            return left

        def parse_primary() -> float:
            ttype, value = peek()
            if ttype == "NUM":
                pos[0] += 1
                return value
            if ttype == "ID":
                pos[0] += 1
                key = _VAR_ALIASES.get(value)
                if key is None:
                    raise MeasurementError(f"Unknown classification variable '{value}'")
                return variables[key]
            if ttype == "-":
                pos[0] += 1
                return -parse_expr(0)
            if ttype == "(":
                pos[0] += 1
                result = parse_expr(0)
                if peek()[0] != ")":
                    raise MeasurementError("Missing ')' in condition")
                pos[0] += 1
                return result
            raise MeasurementError("Invalid condition expression")

        result = parse_expr(0)
        if peek()[0] != "EOF":
            raise MeasurementError("Trailing content in condition")
        return result != 0
    except MeasurementError:
        return False
    except Exception:
        return False


def _apply_op(op: str, left: float, right: float) -> float:
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        if right == 0:
            raise MeasurementError("Division by zero in condition")
        return left / right
    if op == ">=":
        return 1.0 if left >= right else 0.0
    if op == "<=":
        return 1.0 if left <= right else 0.0
    if op == ">":
        return 1.0 if left > right else 0.0
    if op == "<":
        return 1.0 if left < right else 0.0
    if op == "==":
        return 1.0 if left == right else 0.0
    if op == "!=":
        return 1.0 if left != right else 0.0
    if op == "&&":
        return 1.0 if (left != 0 and right != 0) else 0.0
    if op == "||":
        return 1.0 if (left != 0 or right != 0) else 0.0
    raise MeasurementError(f"Unknown operator '{op}'")


# ── Validation helpers ───────────────────────────────────────────


def _require_number_list(value: Any, name: str, max_len: int) -> List[List[float]]:
    if not isinstance(value, list) or len(value) > max_len:
        raise MeasurementError(f"{name} must be a list of points (max {max_len})")
    out: List[List[float]] = []
    for p in value:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            raise MeasurementError(f"{name} entries must be [x, y] pairs")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p):
            raise MeasurementError(f"{name} entries must be finite numbers")
        out.append([float(p[0]), float(p[1])])
    return out


def _parse_measurement(ev: Dict[str, Any], idx: int) -> Dict[str, Any]:
    m = ev.get("measurement")
    if not isinstance(m, dict):
        raise MeasurementError(f"evaluation[{idx}] is missing a measurement block")

    image_path = m.get("image_path")
    if not isinstance(image_path, str) or not image_path or len(image_path) > 500:
        raise MeasurementError(f"evaluation[{idx}].measurement.image_path is invalid")

    width, height = m.get("width"), m.get("height")
    if not (isinstance(width, int) and isinstance(height, int) and 0 < width <= 20000 and 0 < height <= 20000):
        raise MeasurementError(f"evaluation[{idx}].measurement width/height invalid")

    max_mp = m.get("max_mp", None)
    if max_mp is not None and (not isinstance(max_mp, (int, float)) or not math.isfinite(max_mp) or max_mp < 0 or max_mp > 1000):
        raise MeasurementError(f"evaluation[{idx}].measurement.max_mp invalid")

    lut_id = m.get("lut_id")
    if lut_id is not None and (not isinstance(lut_id, str) or len(lut_id) > 100):
        raise MeasurementError(f"evaluation[{idx}].measurement.lut_id invalid")

    # True when the measurement image was already LUT-converted (the LUT was
    # baked into the pixels) — in that case the per-segment LUT must NOT be
    # applied again, or values would be double-corrected.
    lut_applied_to_image = m.get("lut_applied_to_image", False)
    if not isinstance(lut_applied_to_image, bool):
        raise MeasurementError(f"evaluation[{idx}].measurement.lut_applied_to_image invalid")

    class_config = m.get("class_config")
    if class_config is not None and (not isinstance(class_config, str) or len(class_config) > 100):
        raise MeasurementError(f"evaluation[{idx}].measurement.class_config invalid")

    outer = m.get("outer_contour")
    inner = m.get("inner_contour")
    outer_pts = _require_number_list(outer, "outer_contour", 10000) if outer else None
    inner_pts = _require_number_list(inner, "inner_contour", 10000) if inner else None

    # Display settings for server-side image rendering (whitelist-validated)
    run_id = m.get("run_id")
    if run_id is not None and (not isinstance(run_id, str) or not run_id or len(run_id) > 100):
        raise MeasurementError(f"evaluation[{idx}].measurement.run_id invalid")

    run_label = m.get("run_label")
    if run_label is not None and (not isinstance(run_label, str) or len(run_label) > 200):
        raise MeasurementError(f"evaluation[{idx}].measurement.run_label invalid")

    overlay_mode = m.get("overlay_mode", "avg_rgb")
    if overlay_mode not in LABEL_OVERLAY_MODES:
        raise MeasurementError(f"evaluation[{idx}].measurement.overlay_mode invalid")

    overlay_opacity = m.get("overlay_opacity", 0.5)
    if not isinstance(overlay_opacity, (int, float)) or isinstance(overlay_opacity, bool) \
            or not math.isfinite(overlay_opacity) or not 0 <= overlay_opacity <= 1:
        raise MeasurementError(f"evaluation[{idx}].measurement.overlay_opacity invalid")

    show_corrected = m.get("show_corrected", False)
    if not isinstance(show_corrected, bool):
        raise MeasurementError(f"evaluation[{idx}].measurement.show_corrected invalid")

    label_variable = m.get("label_variable", "L*")
    if label_variable not in LABEL_VARIABLES:
        raise MeasurementError(f"evaluation[{idx}].measurement.label_variable invalid")

    # Min-segment threshold (re-applied server-side during verify_evaluations
    # so a report can never contain a segment the user's threshold excluded)
    min_segment_mode = m.get("min_segment_mode", "absolute")
    if min_segment_mode not in ("absolute", "percent"):
        raise MeasurementError(f"evaluation[{idx}].measurement.min_segment_mode invalid")

    min_segment_area = m.get("min_segment_area", 0)
    if not isinstance(min_segment_area, (int, float)) or isinstance(min_segment_area, bool) \
            or not math.isfinite(min_segment_area) or not 0 <= min_segment_area <= 1e12:
        raise MeasurementError(f"evaluation[{idx}].measurement.min_segment_area invalid")

    min_segment_percent = m.get("min_segment_percent", 0)
    if not isinstance(min_segment_percent, (int, float)) or isinstance(min_segment_percent, bool) \
            or not math.isfinite(min_segment_percent) or not 0 <= min_segment_percent <= 100:
        raise MeasurementError(f"evaluation[{idx}].measurement.min_segment_percent invalid")

    return {
        "image_path": image_path,
        "width": width,
        "height": height,
        "max_mp": float(max_mp) if max_mp is not None else None,
        "lut_id": lut_id,
        "lut_applied_to_image": lut_applied_to_image,
        "class_config": class_config,
        "outer": outer_pts,
        "inner": inner_pts,
        "run_id": run_id,
        "run_label": run_label,
        "overlay_mode": overlay_mode,
        "overlay_opacity": float(overlay_opacity),
        "show_corrected": show_corrected,
        "label_variable": label_variable,
        "min_segment_mode": min_segment_mode,
        "min_segment_area": float(min_segment_area),
        "min_segment_percent": float(min_segment_percent),
    }


def _parse_segment_geometry(geo: Any, where: str) -> Dict[str, Any]:
    if not isinstance(geo, dict):
        raise MeasurementError(f"{where} is missing geometry")
    if "polygon" in geo:
        pts = _require_number_list(geo["polygon"], f"{where}.polygon", 10000)
        if len(pts) < 3:
            raise MeasurementError(f"{where} polygon needs >= 3 points")
        return {"polygon": pts}
    if "rect" in geo:
        rect = geo["rect"]
        if not (isinstance(rect, list) and len(rect) == 4 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in rect
        )):
            raise MeasurementError(f"{where} rect must be [x, y, w, h]")
        return {"rect": [float(v) for v in rect]}
    raise MeasurementError(f"{where} needs 'rect' or 'polygon'")


# ── Core verification ────────────────────────────────────────────


def _evaluation_scale(max_mp: Optional[float], width: int, height: int) -> float:
    """Mirror of frontend computeEvaluationScale."""
    if max_mp is None or max_mp <= 0:
        return 1.0
    total_pixels = width * height
    target_pixels = max_mp * 1_000_000
    if target_pixels >= total_pixels:
        return 1.0
    return max(0.1, math.sqrt(target_pixels / total_pixels))


class _ImageCache:
    def __init__(self) -> None:
        self._images: Dict[Tuple[str, int, int, float], np.ndarray] = {}

    def get(self, m: Dict[str, Any]) -> np.ndarray:
        key = (m["image_path"], m["width"], m["height"], m["max_mp"] or 0.0)
        if key not in self._images:
            try:
                resolved = AllowedPathValidator(get_uploads_dir()).validate(m["image_path"])
            except ValueError:
                raise MeasurementError("measurement image is not an accessible upload")
            if not resolved.exists():
                raise MeasurementError("measurement image no longer exists on the server")
            try:
                img = Image.open(resolved).convert("RGB")
            except Exception:
                raise MeasurementError("measurement image could not be read")
            if img.size != (m["width"], m["height"]):
                raise MeasurementError(
                    f"measurement image size {img.size[0]}x{img.size[1]} does not match "
                    f"declared {m['width']}x{m['height']}"
                )
            scale = _evaluation_scale(m["max_mp"], m["width"], m["height"])
            if scale < 1.0:
                sw = max(1, math.floor(m["width"] * scale))
                sh = max(1, math.floor(m["height"] * scale))
                img = img.resize((sw, sh), Image.BILINEAR)
            self._images[key] = np.asarray(img, dtype=np.uint8)
        return self._images[key]


class _LutCache:
    def __init__(self) -> None:
        self._luts: Dict[str, Any] = {}

    def get(self, lut_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not lut_id:
            return None
        if lut_id not in self._luts:
            try:
                data = get_lut_manager().load_lut(lut_id)
            except ValueError:
                data = None
            lut = (data or {}).get("lut")
            if lut is None:
                raise MeasurementError(f"LUT '{lut_id}' not found")
            self._luts[lut_id] = lut
        return self._luts[lut_id]


class _ClassConfigCache:
    def __init__(self) -> None:
        self._configs: Dict[str, Any] = {}

    def get(self, name: Optional[str]):
        if not name:
            return None
        if name not in self._configs:
            try:
                cfg = get_classification_manager().load_config(name)
            except ValueError as e:
                raise MeasurementError(f"classification config ID is invalid: {e}")
            if cfg is None:
                raise MeasurementError(f"classification config '{name}' not found")
            self._configs[name] = cfg
        return self._configs[name]


def _sample_segment(
    img: np.ndarray,
    seg: Dict[str, Any],
    outer: Optional[List[List[float]]],
    inner: Optional[List[List[float]]],
    scale: float,
) -> Optional[Dict[str, Any]]:
    """Sample one segment in scaled image space. Returns None when no pixels match."""
    h_img, w_img = img.shape[:2]
    outer_s = _scale_points(outer, scale)
    inner_s = _scale_points(inner, scale)

    if "polygon" in seg:
        poly = _scale_points(seg["polygon"], scale)
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        bbx = max(0, math.floor(min(xs)))
        bby = max(0, math.floor(min(ys)))
        bbw = math.ceil(max(xs)) - bbx
        bbh = math.ceil(max(ys)) - bby
        if bbw <= 0 or bbh <= 0:
            return None
        xs = np.arange(bbx, min(bbx + bbw, w_img), dtype=np.float64)
        ys = np.arange(bby, min(bby + bbh, h_img), dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        mask = _points_in_polygon(pts, poly)
        if inner_s:
            mask &= ~_points_in_polygon(pts, inner_s)
        area = 0  # replaced by valid pixel count below (client parity)
    else:
        x, y, w, h = (v * scale for v in seg["rect"])
        x0, y0 = int(x), int(y)
        wi, hi = int(w), int(h)
        x0c, y0c = max(0, x0), max(0, y0)
        x1c = min(x0 + wi, w_img)
        y1c = min(y0 + hi, h_img)
        if x0c >= x1c or y0c >= y1c:
            return None
        gx, gy = np.meshgrid(
            np.arange(x0c, x1c, dtype=np.float64),
            np.arange(y0c, y1c, dtype=np.float64),
            indexing="xy",
        )
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        mask = np.ones(len(pts), dtype=bool)
        if outer_s:
            mask &= _points_in_polygon(pts, outer_s)
        if inner_s:
            mask &= ~_points_in_polygon(pts, inner_s)
        area = 0  # replaced by valid pixel count below

    if not mask.any():
        return None

    # Index pixels by (row, col) in scaled image space (both cases share gx/gy)
    rows = gy.ravel()[mask].astype(np.int64)
    cols = gx.ravel()[mask].astype(np.int64)
    flat_idx = rows * w_img + cols
    pixels = img.reshape(-1, 3)[flat_idx]
    if len(pixels) == 0:
        return None
    # Area = valid (ROI-clipped) pixel count in scaled space — matches the
    # client for BOTH polygon and rect segments (calculateSegmentStats).
    area = len(pixels)

    avg_rgb = {
        "r": _round_js(float(pixels[:, 0].mean())),
        "g": _round_js(float(pixels[:, 1].mean())),
        "b": _round_js(float(pixels[:, 2].mean())),
    }
    lab = _srgb_to_lab(pixels)
    avg_lab = {
        "l": _round_js1(float(lab[:, 0].mean())),
        "a": _round_js1(float(lab[:, 1].mean())),
        "b": _round_js1(float(lab[:, 2].mean())),
    }
    hsl = _srgb_to_hsl(pixels)
    avg_hsl = {
        "h": _round_js(float(hsl[:, 0].mean())),
        "s": _round_js(float(hsl[:, 1].mean())),
        "l": _round_js(float(hsl[:, 2].mean())),
    }
    return {"area": int(area), "avg_rgb": avg_rgb, "avg_lab": avg_lab, "avg_hsl": avg_hsl}


def _classify(avg_lab: Dict[str, float], avg_rgb: Dict[str, int], config) -> Optional[str]:
    """First matching rule (by priority) -> rule name, else None."""
    variables = {
        "L_star": avg_lab["l"], "a_star": avg_lab["a"], "b_star": avg_lab["b"],
        "lab_l": avg_lab["l"], "lab_a": avg_lab["a"], "lab_b": avg_lab["b"],
        "ch_c": math.sqrt(avg_lab["a"] ** 2 + avg_lab["b"] ** 2),
        "ch_h": (math.atan2(avg_lab["b"], avg_lab["a"]) * 180 / math.pi + 360) % 360,
        "rgb_r": avg_rgb["r"], "rgb_g": avg_rgb["g"], "rgb_b": avg_rgb["b"],
    }
    for rule in sorted(config.rules, key=lambda r: r.priority):
        if _eval_condition(rule.conditions, variables):
            return rule.name
    return None


def _passes_min_segment(
    area_scaled: int,
    nominal_orig: Optional[float],
    m: Dict[str, Any],
    scale: float,
) -> bool:
    """Safety net mirroring the client's evaluation-time min-segment filter.

    ``area_scaled`` is the valid-pixel count in the (possibly down-sampled)
    evaluation space; the threshold is stored canonically in original-image px².
    Both are normalised to the original space before comparing so the decision
    matches the client exactly.
    """
    area_orig = area_scaled / (scale * scale)
    if m["min_segment_mode"] == "percent":
        pct = m["min_segment_percent"]
        if pct <= 0:
            return True
        if not nominal_orig or nominal_orig <= 0:
            # Nominal (unclipped) size unknown -> cannot evaluate, keep.
            return True
        return area_orig >= (pct / 100.0) * nominal_orig
    min_area = m["min_segment_area"]
    if min_area <= 0:
        return True
    return area_orig >= min_area


def verify_evaluations(evaluations: List[Dict[str, Any]]) -> None:
    """Recompute all segment measurements server-side, in place.

    Every evaluation MUST carry a valid ``measurement`` block; otherwise
    MeasurementError is raised. On success, each segment's avg_lab / avg_hsl /
    area / classification are replaced with values sampled from the stored
    source image (plus server-side LUT correction and classification).

    The client's min-segment threshold is re-applied here: segments below the
    threshold (typically clipped edge segments) are dropped, and evaluations
    left with no segments are removed — so a report can never contain a
    segment the user's threshold excluded.
    """
    if not evaluations:
        return

    images = _ImageCache()
    luts = _LutCache()
    class_configs = _ClassConfigCache()

    kept_evaluations: List[Dict[str, Any]] = []

    for idx, ev in enumerate(evaluations):
        m = _parse_measurement(ev, idx)

        img = images.get(m)
        scale = _evaluation_scale(m["max_mp"], m["width"], m["height"])
        lut = luts.get(m["lut_id"])
        class_cfg = class_configs.get(m["class_config"])

        segments = ev.get("segments")
        if not isinstance(segments, list) or not segments:
            raise MeasurementError(f"evaluation[{idx}] must have a non-empty segments list")
        if len(segments) > 50_000:
            raise MeasurementError(f"evaluation[{idx}] has too many segments (max 50000)")

        kept_segments: List[Dict[str, Any]] = []
        for s_i, seg in enumerate(segments):
            if not isinstance(seg, dict):
                raise MeasurementError(f"evaluation[{idx}].segments[{s_i}] must be an object")
            geo = _parse_segment_geometry(seg.get("geometry"), f"evaluation[{idx}].segments[{s_i}]")
            sample = _sample_segment(img, geo, m["outer"], m["inner"], scale)
            if sample is None:
                # Keep the client value only when the segment legitimately has no
                # pixels (client returns area 0 / zeroed labs in that case)
                sample = {
                    "area": 0,
                    "avg_rgb": {"r": 0, "g": 0, "b": 0},
                    "avg_lab": {"l": 0.0, "a": 0.0, "b": 0.0},
                    "avg_hsl": {"h": 0, "s": 0, "l": 0},
                }

            seg["area"] = sample["area"]
            seg["avg_rgb"] = sample["avg_rgb"]
            seg["avg_lab"] = sample["avg_lab"]
            seg["avg_hsl"] = sample["avg_hsl"]

            lab_for_class = dict(sample["avg_lab"])
            if lut is not None:
                if m["lut_applied_to_image"]:
                    # The source image was already LUT-converted: the sampled
                    # values ARE the corrected values. Applying the LUT again
                    # would double-correct.
                    corrected = (lab_for_class["l"], lab_for_class["a"], lab_for_class["b"])
                else:
                    corrected = apply_lut((lab_for_class["l"], lab_for_class["a"], lab_for_class["b"]), lut)
                lab_for_class = {
                    "l": _round_js1(corrected[0]),
                    "a": _round_js1(corrected[1]),
                    "b": _round_js1(corrected[2]),
                }
                seg["corrected_lab"] = lab_for_class

            if class_cfg is not None:
                label = _classify(lab_for_class, sample["avg_rgb"], class_cfg)
                if label is not None:
                    seg["classification"] = label
                else:
                    seg.pop("classification", None)
            else:
                # No classification configured: the client cannot invent labels
                seg.pop("classification", None)

            # Min-segment threshold (safety net mirroring the client filter).
            if not _passes_min_segment(seg["area"], seg.get("nominal_area"), m, scale):
                continue
            kept_segments.append(seg)

        if not kept_segments:
            # Client already drops evaluations whose segments all fall below the
            # threshold; if one is sent, drop it too so the report stays in parity.
            continue

        ev["segments"] = kept_segments

        # Replace with the validated, normalized block so downstream consumers
        # (image rendering, PDF) see exactly the values the server verified.
        ev["measurement"] = m
        kept_evaluations.append(ev)

    evaluations[:] = kept_evaluations
