"""
Server-side rendering of report run images.

Renders the three image variants (original, evaluated unlabeled, evaluated
labeled) from the stored source image plus the verified segment data. The
client never supplies pixels for these variants; it only supplies display
settings (whitelist-validated), the run label used for captions, and the
detection geometry used for visual chrome (contour outlines).
All colors and label values come from server-verified measurements.

Drawing semantics mirror the frontend composite:
  1. canvas layer (utils/canvasOverlay.ts drawOverlays):
     object label (centered above the ROI) -> segment fills (clipped to the
     outer contour) -> segment labels. Fill alpha is always the store
     overlayOpacity (segmentFill.ts); in classification mode the rule only
     supplies the color.
  2. svg layer (components/workspace/overlays/DetectionOverlayLayer.tsx):
     per-detection palette outline and inner-hole darkening with red dashed
     contour. The "#N (area px²)" label is omitted and the "excluded" tag is
     drawn only on the labeled variant, so the unlabeled variant stays clean.
  Text halos and object/detection outlines are 75% thinner than the live
  workspace overlay so report text stays crisp at display size.

Font sizes are proportional to the rendered width (not the source width) so
labels stay readable at report display size; the frontend uses fixed CSS-px
fonts for the svg layer and image-px fonts for the canvas layer.
"""

from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from common.security import AllowedPathValidator, get_uploads_dir
from config.classification_manager import get_classification_manager
from reports.statistics import evaluation_run_tags
from reports.measurement_verify import (
    MeasurementError,
    _require_number_list,
    _scale_points,
    _srgb_to_hsl,
)

MAX_RENDER_WIDTH = 1500

# Detection overlay palette (DetectionOverlayLayer.tsx)
DETECTION_COLORS = ["#FFD700", "#00FFFF", "#FF69B4", "#7FFF00", "#FF4500"]

# Limits for client-supplied detection chrome (display-only, sanitized)
MAX_RUNS_WITH_DETECTIONS = 50
MAX_DETECTIONS_PER_RUN = 500
MAX_DETECTION_POINTS = 10_000

# ── Font (DejaVuSans ships with matplotlib, which is a project dependency) ──

_FONT_CACHE: Dict[str, Optional[ImageFont.FreeTypeFont]] = {}


def _font_path(bold: bool) -> Optional[str]:
    try:
        import matplotlib
        d = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        p = d / name
        return str(p) if p.exists() else None
    except Exception:
        return None


def _font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    key = f"{size}:{bold}"
    if key not in _FONT_CACHE:
        path = _font_path(bold)
        _FONT_CACHE[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _FONT_CACHE[key]  # type: ignore[return-value]


# ── Color helpers (mirror frontend/src/utils/color.ts) ─────────────


def _round_js(v: float) -> int:
    return int(math.floor(v + 0.5))


def _lab_to_rgb(l: float, a: float, b: float) -> Tuple[int, int, int]:
    fy = (l + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200
    delta = 6 / 29

    def finv(t: float) -> float:
        return t * t * t if t > delta else 3 * delta * delta * (t - 4 / 29)

    x = finv(fx) * 0.95047
    y = finv(fy)
    z = finv(fz) * 1.08883
    r_lin = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g_lin = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    b_lin = x * 0.0556434 + y * -0.2040259 + z * 1.0572252

    def compand(c: float) -> float:
        c = max(0.0, min(1.0, c))
        return 1.055 * c ** (1 / 2.4) - 0.055 if c > 0.0031308 else 12.92 * c

    return (_round_js(compand(r_lin) * 255), _round_js(compand(g_lin) * 255), _round_js(compand(b_lin) * 255))


def _hex_to_rgb(hex_color: str) -> Optional[Tuple[int, int, int]]:
    m = re.match(r"^#([0-9a-fA-F]{6})$", hex_color or "")
    if not m:
        return None
    h = m.group(1)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ── Label formatting (mirror canvasOverlay.ts formatSegmentLabel / formatObjectLabel) ──


def _format_object_label(object_id: str) -> str:
    base = re.sub(r"_line_\d+$", "", object_id or "")
    m = re.match(r"^(?:run\d+_)?obj_(\d+)$", base, re.IGNORECASE)
    if m:
        return f"ID {int(m.group(1)) + 1}"
    return base.replace("_", " ").strip()


def _format_segment_label(
    seg: Dict[str, Any],
    label_variable: str,
    show_corrected: bool,
    has_lut: bool,
) -> str:
    use_corrected = bool(show_corrected and has_lut and seg.get("corrected_lab"))
    lab = seg.get("corrected_lab") if use_corrected else seg.get("avg_lab") or {}
    rgb = seg.get("avg_rgb") or {}
    l, a, b = lab.get("l", 0.0), lab.get("a", 0.0), lab.get("b", 0.0)
    r, g, bl = rgb.get("r", 0), rgb.get("g", 0), rgb.get("b", 0)

    if label_variable == "R":
        return f"R:{r}"
    if label_variable == "G":
        return f"G:{g}"
    if label_variable == "B":
        return f"B:{bl}"
    if label_variable == "a*":
        return f"a*:{a:.1f}"
    if label_variable == "b*":
        return f"b*:{b:.1f}"
    if label_variable == "S" or label_variable == "H":
        hsl = _srgb_to_hsl(np.array([[[r, g, bl]]], dtype=np.uint8))[0]
        return f"H:{int(hsl[0])}" if label_variable == "H" else f"S:{int(hsl[1])}"
    if label_variable == "C":
        return f"C:{math.sqrt(a * a + b * b):.1f}"
    if label_variable == "h\u00b0":
        return f"h\u00b0:{(math.atan2(b, a) * 180 / math.pi + 360) % 360:.1f}"
    if label_variable == "Shade":
        return str(seg.get("classification") or f"L*:{l:.1f}")
    return f"L*:{l:.1f}"


# ── Image loading ──────────────────────────────────────────────────


def _load_run_image(m: Dict[str, Any]) -> np.ndarray:
    try:
        resolved = AllowedPathValidator(get_uploads_dir()).validate(m["image_path"])
    except ValueError:
        raise MeasurementError("run image is not an accessible upload")
    if not resolved.exists():
        raise MeasurementError("run image no longer exists on the server")
    try:
        img = Image.open(resolved).convert("RGB")
    except Exception:
        raise MeasurementError("run image could not be read")
    if img.size != (m["width"], m["height"]):
        raise MeasurementError("run image size does not match declared size")
    return np.asarray(img, dtype=np.uint8)


# ── Detection chrome sanitization (display-only client data) ─────────


def sanitize_run_detections(run_detections: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Validate client-supplied per-run detection geometry.

    Detections are display chrome for the rendered run images (contour
    outlines). They are not reported values, but they are strictly
    validated so a hostile client cannot blow up rendering.
    """
    if run_detections is None:
        return {}
    if not isinstance(run_detections, dict):
        raise MeasurementError("run_detections must be an object")
    if len(run_detections) > MAX_RUNS_WITH_DETECTIONS:
        raise MeasurementError(f"run_detections has too many runs (max {MAX_RUNS_WITH_DETECTIONS})")

    out: Dict[str, List[Dict[str, Any]]] = {}
    for run_id, dets in run_detections.items():
        where = f"run_detections[{run_id}]"
        if not isinstance(run_id, str) or not run_id or len(run_id) > 100:
            raise MeasurementError("run_detections keys must be non-empty strings (max 100)")
        if not isinstance(dets, list) or len(dets) > MAX_DETECTIONS_PER_RUN:
            raise MeasurementError(f"{where} must be a list (max {MAX_DETECTIONS_PER_RUN})")

        cleaned: List[Dict[str, Any]] = []
        for i, det in enumerate(dets):
            dw = f"{where}[{i}]"
            if not isinstance(det, dict):
                raise MeasurementError(f"{dw} must be an object")
            oid = det.get("object_id")
            if not isinstance(oid, str) or not oid or len(oid) > 100:
                raise MeasurementError(f"{dw}.object_id is invalid")
            area = det.get("area")
            if not isinstance(area, (int, float)) or isinstance(area, bool) \
                    or not math.isfinite(area) or not 0 <= area <= 1e12:
                raise MeasurementError(f"{dw}.area is invalid")

            contour_raw = det.get("contour_points")
            contour = _require_number_list(contour_raw, f"{dw}.contour_points", MAX_DETECTION_POINTS) \
                if contour_raw else None
            inner_raw = det.get("inner_contour_points")
            inner = _require_number_list(inner_raw, f"{dw}.inner_contour_points", MAX_DETECTION_POINTS) \
                if inner_raw else None

            bb_out: Optional[Dict[str, float]] = None
            bb = det.get("bounding_box")
            if bb is not None:
                if not isinstance(bb, dict):
                    raise MeasurementError(f"{dw}.bounding_box must be an object")
                x, y, w, h = bb.get("x"), bb.get("y"), bb.get("width"), bb.get("height")
                if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                           for v in (x, y, w, h)):
                    raise MeasurementError(f"{dw}.bounding_box fields must be finite numbers")
                if not (w > 0 and h > 0) or max(x, y, w, h) > 20000:
                    raise MeasurementError(f"{dw}.bounding_box is out of range")
                bb_out = {"x": float(x), "y": float(y), "width": float(w), "height": float(h)}

            if contour is None and bb_out is None:
                raise MeasurementError(f"{dw} needs contour_points or bounding_box")

            cleaned.append({
                "object_id": oid,
                "area": float(area),
                "contour_points": contour,
                "inner_contour_points": inner,
                "bounding_box": bb_out,
            })
        out[run_id] = cleaned
    return out


# ── Geometry helpers ────────────────────────────────────────────────


def _roi_mask(size: Tuple[int, int], outer: Optional[List[List[float]]],
              scale: float) -> Optional[Image.Image]:
    """Clip mask from the outer contour only (frontend clips outer + evenodd)."""
    if not outer:
        return None
    mask = Image.new("L", size, 0)
    d = ImageDraw.Draw(mask)
    d.polygon(_scale_points(outer, scale), fill=255)
    return mask


def _segment_path(seg: Dict[str, Any], scale: float) -> Optional[Tuple[str, List[Tuple[float, float]]]]:
    geo = seg.get("geometry") or {}
    if "polygon" in geo and geo["polygon"]:
        return "polygon", [(p[0] * scale, p[1] * scale) for p in geo["polygon"]]
    if "rect" in geo and len(geo["rect"]) == 4:
        x, y, w, h = (v * scale for v in geo["rect"])
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        return "polygon", pts
    return None


def _segment_center(seg: Dict[str, Any], scale: float) -> Optional[Tuple[float, float]]:
    geo = seg.get("geometry") or {}
    if "polygon" in geo and geo["polygon"]:
        pts = geo["polygon"]
        return (sum(p[0] for p in pts) / len(pts) * scale, sum(p[1] for p in pts) * scale / len(pts))
    if "rect" in geo and len(geo["rect"]) == 4:
        x, y, w, h = geo["rect"]
        return ((x + w / 2) * scale, (y + h / 2) * scale)
    return None


def _detection_points(det: Dict[str, Any], scale: float) -> Optional[List[Tuple[float, float]]]:
    """Scaled outer contour of a detection (contour or bbox corners)."""
    contour = det.get("contour_points")
    if contour:
        return _scale_points(contour, scale)
    bb = det.get("bounding_box")
    if bb:
        x, y = bb["x"] * scale, bb["y"] * scale
        w, h = bb["width"] * scale, bb["height"] * scale
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    return None


def _dashed_polygon(d: ImageDraw.ImageDraw, pts: List[Tuple[float, float]],
                    color: Tuple[int, int, int, int], width: int,
                    dash: float, gap: float) -> None:
    """Stroke a closed polygon with a dash pattern (PIL has no native dashes)."""
    n = len(pts)
    if n < 2:
        return
    segs: List[Tuple[float, float, float, float, float]] = []
    total = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        length = math.hypot(x2 - x1, y2 - y1)
        segs.append((x1, y1, x2, y2, length))
        total += length
    if total <= 0:
        return
    period = dash + gap
    s = 0.0
    while s < total:
        end = min(s + dash, total)
        pos = 0.0
        for (x1, y1, x2, y2, length) in segs:
            if length <= 0:
                continue
            a = max(0.0, s - pos)
            b = max(0.0, min(end - pos, length))
            if b > a:
                d.line([
                    (x1 + (x2 - x1) * a / length, y1 + (y2 - y1) * a / length),
                    (x1 + (x2 - x1) * b / length, y1 + (y2 - y1) * b / length),
                ], fill=color, width=max(1, width))
            pos += length
            if end <= pos:
                break
        s += period


# ── Rendering ──────────────────────────────────────────────────────


class _Metrics:
    """Font/stroke sizes proportional to the rendered width.

    Calibrated so text is readable at report display size (~640px for a
    1500px render), while the frontend uses fixed CSS-px svg fonts and
    image-px canvas fonts.
    """

    def __init__(self, rw: int, scale: float):
        self.seg_font = max(12, _round_js(rw * 0.014))
        # Text halos and object/detection outlines are 75% thinner than the
        # live workspace overlay so report text stays crisp at display size.
        self.seg_stroke = max(1, _round_js(self.seg_font * 0.2 * 0.25))
        self.obj_font = max(16, _round_js(rw * 0.017))
        self.obj_stroke = max(1, _round_js(self.obj_font * 0.19 * 0.25))
        self.excl_font = max(10, _round_js(rw * 0.013))
        self.det_stroke = max(1, _round_js(rw * 0.0025 * 0.25))
        self.inner_stroke = max(1, _round_js(rw * 0.0017 * 0.25))
        self.obj_offset = max(6, _round_js(14 * scale))
        self.dash = max(6.0, rw * 0.009)
        self.gap = max(3.0, rw * 0.0045)


def _fill_color(seg: Dict[str, Any], m: Dict[str, Any],
                rules_by_name: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """RGBA fill for one segment (mirrors computeSegmentFillColor).

    The alpha is ALWAYS the store overlayOpacity; in classification mode the
    rule only contributes the color (segmentFill.ts).
    """
    opacity = float(m.get("overlay_opacity", 0.5))
    if m.get("overlay_mode") == "classification":
        label = seg.get("classification")
        rule = rules_by_name.get(str(label)) if label else None
        rgb = _hex_to_rgb(getattr(rule, "color", "") or "") if rule else None
        if rgb:
            return (*rgb, _round_js(opacity * 255))
        avg = seg.get("avg_rgb") or {"r": 0, "g": 0, "b": 0}
        return (int(avg["r"]), int(avg["g"]), int(avg["b"]), _round_js(opacity * 255))

    use_corrected = bool(m.get("show_corrected") and m.get("has_lut") and seg.get("corrected_lab"))
    if use_corrected:
        lab = seg["corrected_lab"]
        return (*_lab_to_rgb(lab["l"], lab["a"], lab["b"]), _round_js(opacity * 255))
    avg = seg.get("avg_rgb") or {"r": 0, "g": 0, "b": 0}
    return (int(avg["r"]), int(avg["g"]), int(avg["b"]), _round_js(opacity * 255))


def _draw_text(d: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str,
               font: ImageFont.ImageFont, stroke: int, anchor: str,
               fill=(255, 255, 255, 255), stroke_fill=(0, 0, 0, 204)) -> None:
    d.text(xy, text, font=font, fill=fill, stroke_width=stroke,
           stroke_fill=stroke_fill, anchor=anchor)


def _draw_object_label(
    canvas: Image.Image, size: Tuple[int, int],
    label: str, det_pts: Optional[List[Tuple[float, float]]],
    det_bb: Optional[Dict[str, float]], metrics: _Metrics,
) -> Image.Image:
    """Object label centered above the ROI (canvas layer, unclipped).

    ``det_pts``/``det_bb`` are already scaled to render pixels.
    """
    if det_pts:
        lx = (min(p[0] for p in det_pts) + max(p[0] for p in det_pts)) / 2
        ly = min(p[1] for p in det_pts) - metrics.obj_offset
    elif det_bb:
        lx = det_bb["x"] + det_bb["width"] / 2
        ly = det_bb["y"] - 4
    else:
        return canvas
    if not label or lx < 0 or ly < metrics.obj_font:
        return canvas
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    _draw_text(ImageDraw.Draw(layer), (lx, ly - 2), label,
               _font(metrics.obj_font), metrics.obj_stroke, "ms")
    return Image.alpha_composite(canvas, layer)


def _draw_detection_chrome(
    canvas: Image.Image, size: Tuple[int, int],
    det: Dict[str, Any], det_idx: int,
    inner_pts: Optional[List[Tuple[float, float]]],
    metrics: _Metrics,
    with_labels: bool = True,
) -> Image.Image:
    """Detection overlay layer (mirrors DetectionOverlayLayer.tsx).

    ``det`` points/box and ``inner_pts`` are already scaled to render pixels.
    Only the palette outline and inner-hole shading are drawn — the "#N
    (area px²)" label is omitted, and the "excluded" tag only when
    ``with_labels`` (so the unlabeled variant stays unlabeled).
    """
    outer_pts = _detection_points(det, 1.0)
    if not outer_pts:
        return canvas

    color = _hex_to_rgb(DETECTION_COLORS[det_idx % len(DETECTION_COLORS)]) or (255, 215, 0)

    def _layer() -> Image.Image:
        return Image.new("RGBA", size, (0, 0, 0, 0))

    # 1) hasInner: tint the whole object with the palette color @ 0x33 (20%)
    #    (separate composite: PIL fills replace, they don't blend, within a layer)
    if inner_pts:
        tint = _layer()
        ImageDraw.Draw(tint).polygon(outer_pts, fill=(*color, 0x33))
        canvas = Image.alpha_composite(canvas, tint)
    # 2) Outer outline
    layer = _layer()
    ImageDraw.Draw(layer).line(outer_pts + [outer_pts[0]], fill=(*color, 255),
                               width=metrics.det_stroke, joint="curve")
    canvas = Image.alpha_composite(canvas, layer)
    # 3) hasInner: darken the hole, red dashed contour, "excluded" tag
    if inner_pts:
        hlayer = _layer()
        hd = ImageDraw.Draw(hlayer)
        hd.polygon(inner_pts, fill=(0, 0, 0, 128))
        _dashed_polygon(hd, inner_pts, (255, 68, 68, 255), metrics.inner_stroke,
                        metrics.dash, metrics.gap)
        if with_labels:
            _draw_text(hd, (inner_pts[0][0], inner_pts[0][1]), "excluded",
                       _font(metrics.excl_font), 0, "ls",
                       fill=(255, 68, 68, 255), stroke_fill=(0, 0, 0, 204))
        canvas = Image.alpha_composite(canvas, hlayer)

    return canvas


def _render_variant(
    base: Image.Image,
    evaluations: List[Dict[str, Any]],
    m: Dict[str, Any],
    scale: float,
    rules_by_name: Dict[str, Any],
    with_labels: bool,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Image.Image:
    size = base.size
    metrics = _Metrics(base.size[0], scale)
    has_lut = bool(m.get("has_lut"))
    det_map: Dict[str, int] = {d["object_id"]: i for i, d in enumerate(detections or [])}

    canvas = base.convert("RGBA")

    for ev in evaluations:
        ev_m = ev.get("measurement") or {}
        outer = ev_m.get("outer")
        inner = ev_m.get("inner")
        # Collected evaluations are renumbered (run0_obj_0) for display, so
        # match the detection overlay via the preserved original detection id.
        base_id = ev.get("detection_id")
        if not isinstance(base_id, str) or not base_id:
            base_id = re.sub(r"_line_\d+$", "", str(ev.get("object_id", "")))
        det_idx = det_map.get(base_id)
        det = (detections or [])[det_idx] if det_idx is not None else None
        # Detections arrive pre-scaled to render pixels (render_run_images);
        # scaling them again would drift the object labels on wide images.
        det_pts = _detection_points(det, 1.0) if det else None
        det_bb = det.get("bounding_box") if det else None
        mask = _roi_mask(size, outer, scale)

        # 1) Object label BEFORE clipping (appears outside the ROI)
        if with_labels:
            canvas = _draw_object_label(
                canvas, size, _format_object_label(str(ev.get("object_id", ""))),
                det_pts, det_bb, metrics,
            )

        # 2) Segment fills (clipped to the OUTER contour only, like the client)
        layer = Image.new("RGBA", size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for seg in ev.get("segments") or []:
            path = _segment_path(seg, scale)
            if not path:
                continue
            _, pts = path
            fill = _fill_color(seg, m, rules_by_name)
            d.polygon(pts, fill=fill, outline=(255, 255, 255, 179), width=max(1, _round_js(scale)))
        if mask is not None:
            layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
        canvas = Image.alpha_composite(canvas, layer)

        # 3) Segment labels (clipped to the outer contour)
        if with_labels:
            layer = Image.new("RGBA", size, (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            for seg in ev.get("segments") or []:
                center = _segment_center(seg, scale)
                if not center:
                    continue
                text = _format_segment_label(seg, m.get("label_variable", "L*"),
                                             bool(m.get("show_corrected")), has_lut)
                if not text:
                    continue
                _draw_text(d, center, text, _font(metrics.seg_font), metrics.seg_stroke, "mm")
            if mask is not None:
                layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
            canvas = Image.alpha_composite(canvas, layer)

        # 4) Detection chrome (svg layer sits on top in the frontend)
        if det is not None:
            inner_pts = _scale_points(inner, scale) if inner else None
            canvas = _draw_detection_chrome(canvas, size, det, det_idx, inner_pts,
                                            metrics, with_labels)

    return canvas.convert("RGB")


def _to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _prepare_run(
    m: Dict[str, Any],
    evaluations: List[Dict[str, Any]],
    detections: Optional[List[Dict[str, Any]]],
    max_width: Optional[int],
) -> Tuple[str, Image.Image, Dict[str, Any], float,
           Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Shared per-run setup for the data-URI and byte renderers.

    Loads the stored image, computes the render scale (``max_width`` None =
    full resolution), and resolves detection chrome / classification rules /
    LUT presence / the run key label.
    """
    arr = _load_run_image(m)
    w, h = int(m["width"]), int(m["height"])
    scale = 1.0 if max_width is None else min(1.0, max_width / w)
    if scale < 1.0:
        rw, rh = max(1, _round_js(w * scale)), max(1, _round_js(h * scale))
        base = Image.fromarray(arr).resize((rw, rh), Image.BILINEAR)
    else:
        base = Image.fromarray(arr)

    # Detection chrome points arrive in original image pixels; scale once
    scaled_detections: Optional[List[Dict[str, Any]]] = None
    if detections:
        scaled_detections = []
        for det in detections:
            sd = dict(det)
            if det.get("contour_points"):
                sd["contour_points"] = _scale_points(det["contour_points"], scale)
            if det.get("bounding_box"):
                bb = det["bounding_box"]
                sd["bounding_box"] = {
                    "x": bb["x"] * scale, "y": bb["y"] * scale,
                    "width": bb["width"] * scale, "height": bb["height"] * scale,
                }
            scaled_detections.append(sd)

    # Classification rules (name -> rule) for fill colors
    rules_by_name: Dict[str, Any] = {}
    if m.get("overlay_mode") == "classification" and m.get("class_config"):
        try:
            cfg = get_classification_manager().load_config(m["class_config"])
        except ValueError:
            cfg = None
        if cfg is not None:
            for rule in cfg.rules:
                if rule.name:
                    rules_by_name[rule.name] = rule

    # LUT presence (for corrected-value labels/fills)
    has_lut = False
    if m.get("lut_id"):
        try:
            from calibration.lut_manager import get_lut_manager
            data = get_lut_manager().load_lut(m["lut_id"])
            has_lut = bool((data or {}).get("lut"))
        except ValueError:
            has_lut = False
    m = dict(m)
    m["has_lut"] = has_lut

    # The collector tags (e.g. "side: top") identify the run better than the
    # generic "Run N" label; mirror the frontend preview keying.
    run_tags = evaluation_run_tags(evaluations[0]) if evaluations else []
    display = (
        " ".join(f"{k}:{v}" for k, v in run_tags)
        if run_tags
        else (m.get("run_label") or "")
    )
    label = _run_key_label(display)
    return label, base, m, scale, scaled_detections, rules_by_name


def render_run_images(
    m: Dict[str, Any],
    evaluations: List[Dict[str, Any]],
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Render the three variants for one run as data URIs (report display size).

    ``m`` is the run-level measurement context (validated by
    measurement_verify._parse_measurement). ``evaluations`` are verified
    evaluations. ``detections`` is the sanitized per-run detection chrome
    (optional).

    Returns {"<key>_original": uri, "<key>_evaluated_unlabeled": uri,
    "<key>_evaluated_labeled": uri}.
    """
    label, base, m2, scale, sd, rules = _prepare_run(
        m, evaluations, detections, MAX_RENDER_WIDTH
    )
    return {
        f"{label}_original": _to_data_uri(base),
        f"{label}_evaluated_unlabeled": _to_data_uri(
            _render_variant(base, evaluations, m2, scale, rules, False, sd)),
        f"{label}_evaluated_labeled": _to_data_uri(
            _render_variant(base, evaluations, m2, scale, rules, True, sd)),
    }


def render_run_image_bytes(
    m: Dict[str, Any],
    evaluations: List[Dict[str, Any]],
    detections: Optional[List[Dict[str, Any]]] = None,
    max_width: Optional[int] = None,
) -> Dict[str, bytes]:
    """Render the three variants for one run as PNG bytes.

    Same as :func:`render_run_images` but returns raw PNG bytes instead of
    data URIs. ``max_width`` None renders at full source resolution (used by
    the data package so external tools see full-quality images).

    Returns {"<key>_original": bytes, "<key>_evaluated_unlabeled": bytes,
    "<key>_evaluated_labeled": bytes}.
    """
    label, base, m2, scale, sd, rules = _prepare_run(
        m, evaluations, detections, max_width
    )
    return {
        f"{label}_original": _to_png(base),
        f"{label}_evaluated_unlabeled": _to_png(
            _render_variant(base, evaluations, m2, scale, rules, False, sd)),
        f"{label}_evaluated_labeled": _to_png(
            _render_variant(base, evaluations, m2, scale, rules, True, sd)),
    }


def _run_key_label(run_label: Optional[str]) -> str:
    """Mirror the frontend safeLabel: strip unsafe chars, spaces -> _, lowercase."""
    if not run_label:
        return "run"
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\s]", "", run_label)
    key = re.sub(r"\s+", "_", cleaned).lower()
    return key or "run"
