"""
Server-side measurements CSV export (for the report data package).

Builds a complete, long-format CSV of every verified segment: the raw values
sampled from the stored source image (avg_rgb / avg_lab / avg_hsl), the
evaluated values (LUT-corrected LAB, classification), the segment geometry
(bounding box, centroid, type, point count) and the parent detection's area /
bounding box. This is exactly the data the report is calculated from, so it
can be re-checked externally. Pixel-level evaluation data is intentionally NOT
exported (it is large and already visible in the overlay images).
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional, Tuple


# Column order for measurements.csv.
_COLUMNS = [
    "run_id", "run_label", "object_id", "detection_id", "segment_index",
    "lut_id", "lut_applied_to_image",
    "segment_area_px", "segment_nominal_area_px",
    "raw_r", "raw_g", "raw_b",
    "raw_h", "raw_s", "raw_l",
    "raw_l_star", "raw_a_star", "raw_b_star",
    "corrected_l_star", "corrected_a_star", "corrected_b_star",
    "classification",
    "geom_type", "geom_bbox_x", "geom_bbox_y", "geom_bbox_w", "geom_bbox_h",
    "geom_cx", "geom_cy", "geom_point_count",
    "det_area_px", "det_bbox_x", "det_bbox_y", "det_bbox_w", "det_bbox_h",
]


def _geometry_summary(geo: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Reduce a segment geometry to (type, bbox x/y/w/h, centroid x/y, npts)."""
    out: Dict[str, Any] = {
        "type": "", "bbox": (None, None, None, None),
        "centroid": (None, None), "npts": 0,
    }
    if not isinstance(geo, dict):
        return out
    if "rect" in geo and isinstance(geo["rect"], list) and len(geo["rect"]) == 4:
        x, y, w, h = (float(v) for v in geo["rect"])
        out["type"] = "rect"
        out["bbox"] = (x, y, w, h)
        out["centroid"] = (x + w / 2, y + h / 2)
        out["npts"] = 0
        return out
    pts = geo.get("polygon")
    if isinstance(pts, list) and pts:
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        out["type"] = "polygon"
        out["bbox"] = (minx, miny, maxx - minx, maxy - miny)
        out["centroid"] = (sum(xs) / len(xs), sum(ys) / len(ys))
        out["npts"] = len(pts)
        return out
    return out


def _detection_lookup(
    run_detections: Optional[Dict[str, List[Dict[str, Any]]]],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Map run_id -> {object_id: detection} for the area/bbox join."""
    lookup: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for run_id, dets in (run_detections or {}).items():
        by_obj: Dict[str, Dict[str, Any]] = {}
        for det in dets or []:
            oid = det.get("object_id")
            if oid:
                by_obj[str(oid)] = det
        lookup[run_id] = by_obj
    return lookup


def _base_detection_id(ev: Dict[str, Any]) -> str:
    det_id = ev.get("detection_id")
    if isinstance(det_id, str) and det_id:
        return det_id
    import re
    return re.sub(r"_line_\d+$", "", str(ev.get("object_id", "")))


def build_measurements_csv(
    evaluations: List[Dict[str, Any]],
    run_detections: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> str:
    """Render the verified evaluations as a CSV string (long format, one row
    per segment).

    ``evaluations`` must be server-verified (see measurement_verify
    .verify_evaluations) so the values are authoritative. ``run_detections``
    is the sanitized per-run detection geometry (optional), used to attach the
    parent detection's area and bounding box to each segment row.
    """
    det_lookup = _detection_lookup(run_detections)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(_COLUMNS)

    for ev in evaluations or []:
        m = ev.get("measurement") or {}
        run_id = m.get("run_id") or ""
        run_label = m.get("run_label") or ""
        object_id = str(ev.get("object_id", ""))
        det_id = _base_detection_id(ev)
        lut_id = m.get("lut_id") or ""
        lut_applied = bool(m.get("lut_applied_to_image"))
        by_obj = det_lookup.get(str(run_id), {})
        det = by_obj.get(det_id)

        det_area: Optional[float] = None
        det_bb: Tuple[Optional[float], Optional[float], Optional[float], Optional[float]] = (
            None, None, None, None
        )
        if isinstance(det, dict):
            det_area = det.get("area")
            bb = det.get("bounding_box")
            if isinstance(bb, dict):
                det_bb = (
                    bb.get("x"), bb.get("y"), bb.get("width"), bb.get("height"),
                )

        for s_i, seg in enumerate(ev.get("segments") or []):
            geo = _geometry_summary(seg.get("geometry"))
            gtype = geo["type"]
            gbx, gby, gbw, gbh = geo["bbox"]
            gcx, gcy = geo["centroid"]

            avg_rgb = seg.get("avg_rgb") or {}
            avg_lab = seg.get("avg_lab") or {}
            avg_hsl = seg.get("avg_hsl") or {}
            corrected = seg.get("corrected_lab") or {}

            writer.writerow([
                run_id, run_label, object_id, det_id, s_i,
                lut_id, lut_applied,
                seg.get("area", 0),
                seg.get("nominal_area", ""),
                avg_rgb.get("r", ""), avg_rgb.get("g", ""), avg_rgb.get("b", ""),
                avg_hsl.get("h", ""), avg_hsl.get("s", ""), avg_hsl.get("l", ""),
                avg_lab.get("l", ""), avg_lab.get("a", ""), avg_lab.get("b", ""),
                corrected.get("l", ""), corrected.get("a", ""), corrected.get("b", ""),
                seg.get("classification", ""),
                gtype, gbx, gby, gbw, gbh, gcx, gcy, geo["npts"],
                det_area, det_bb[0], det_bb[1], det_bb[2], det_bb[3],
            ])

    return buf.getvalue()
