"""
Report Generation API Routes.
Template CRUD + report generation with PDF output.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from auth import get_current_user_from_cookies
from calibration.lut_manager import get_lut_manager
from common.security import sanitize_filename_id
from reports.generators.pdf_generator import PdfGenerator
from reports.image_render import render_run_images, sanitize_run_detections
from reports.measurement_verify import MeasurementError, verify_evaluations
from reports.models import (
    ImageMeta,
    ReportGenerationRequest,
    ReportGenerationResult,
    ReportGroup,
    ReportTag,
    ReportTemplate,
    TestdataValues,
)
from reports.session_manager import get_session_manager
from reports.statistics import compute_all_statistics
from reports.template_manager import get_template_manager

router = APIRouter()

REPORTS_DIR = Path(__file__).parent.parent.parent / "data" / "reports"

# ── Input limits (DoS protection) ─────────────────────────────────
MAX_EVALUATIONS = 2000
MAX_SEGMENTS_PER_EVALUATION = 50_000
MAX_IMAGES = 128
MAX_IMAGE_URI_CHARS = 25_000_000
MAX_TOTAL_IMAGE_CHARS = 200_000_000
MAX_TAGS = 500
MAX_TAG_FIELD_LEN = 200
MAX_GROUPING_KEYS = 10
MAX_NAMES = 500
MAX_NAME_LEN = 200
MAX_META_FIELD_LEN = 200
MAX_IMAGE_META = 128
MAX_IMAGE_META_FIELD_LEN = 500
MAX_SESSION_ID_LEN = 100
MAX_TOTAL_GEO_POINTS = 2_000_000
MAX_DATA_PACKAGE_ENTRIES = 512


# ── Data package models ───────────────────────────────────────────


class DataPackageInclude(BaseModel):
    """Which components to bundle into the data package ZIP."""
    originals: bool = True
    corrected: bool = True
    overlays_labeled: bool = True
    overlays_unlabeled: bool = True
    lut: bool = True
    csv: bool = True


class DataPackageRequest(ReportGenerationRequest):
    """Same payload as report generation, plus which components to include.

    The data package is a ZIP of the verified measurement data: the true raw
    source images, LUT-corrected images, full-resolution overlay renders, the
    LUT profile(s) + calibration chart image, and a measurements CSV — plus a
    manifest.json. Everything is server-derived (client values are never
    trusted).
    """
    include: DataPackageInclude = Field(default_factory=DataPackageInclude)


# ── Payload validation ────────────────────────────────────────────


def _validate_evaluations(evaluations: Any) -> None:
    """Validate structure and size of evaluations (inline or from a session)."""
    if not isinstance(evaluations, list):
        raise HTTPException(status_code=400, detail="evaluations must be a list")
    if len(evaluations) > MAX_EVALUATIONS:
        raise HTTPException(
            status_code=413,
            detail=f"Too many evaluations: {len(evaluations)} (max {MAX_EVALUATIONS})",
        )
    total_geo_points = 0
    for i, ev in enumerate(evaluations):
        if not isinstance(ev, dict):
            raise HTTPException(status_code=400, detail=f"evaluation[{i}] must be an object")
        segments = ev.get("segments")
        if segments is None:
            continue
        if not isinstance(segments, list):
            raise HTTPException(status_code=400, detail=f"evaluation[{i}].segments must be a list")
        if len(segments) > MAX_SEGMENTS_PER_EVALUATION:
            raise HTTPException(
                status_code=413,
                detail=f"evaluation[{i}] has too many segments (max {MAX_SEGMENTS_PER_EVALUATION})",
            )
        for j, seg in enumerate(segments):
            if not isinstance(seg, dict):
                raise HTTPException(
                    status_code=400,
                    detail=f"evaluation[{i}].segments[{j}] must be an object",
                )
            for field in ("avg_lab", "avg_hsl"):
                if field in seg and not isinstance(seg[field], dict):
                    raise HTTPException(
                        status_code=400,
                        detail=f"evaluation[{i}].segments[{j}].{field} must be an object",
                    )
            geo = seg.get("geometry")
            if isinstance(geo, dict) and isinstance(geo.get("polygon"), list):
                total_geo_points += len(geo["polygon"])
    if total_geo_points > MAX_TOTAL_GEO_POINTS:
        raise HTTPException(
            status_code=413,
            detail=f"Too many geometry points: {total_geo_points} (max {MAX_TOTAL_GEO_POINTS})",
        )


def _validate_tags(tags: Any) -> None:
    """Validate size and shape of tags (ReportTag objects or raw session dicts)."""
    if tags is None:
        return
    if not isinstance(tags, list):
        raise HTTPException(status_code=400, detail="tags must be a list")
    if len(tags) > MAX_TAGS:
        raise HTTPException(status_code=413, detail=f"Too many tags (max {MAX_TAGS})")
    for t in tags:
        if isinstance(t, ReportTag):
            key, value = t.key, t.value
        elif isinstance(t, dict):
            key, value = t.get("key"), t.get("value")
        else:
            raise HTTPException(status_code=400, detail="each tag must be an object")
        if not isinstance(key, str) or not isinstance(value, str):
            raise HTTPException(status_code=400, detail="tag key/value must be strings")
        if len(key) > MAX_TAG_FIELD_LEN or len(value) > MAX_TAG_FIELD_LEN:
            raise HTTPException(
                status_code=400,
                detail=f"tag key/value too long (max {MAX_TAG_FIELD_LEN} chars)",
            )


def _validate_grouping_keys(keys: Any) -> None:
    if keys is None:
        return
    if not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
        raise HTTPException(status_code=400, detail="groupingKeys must be a list of strings")
    if len(keys) > MAX_GROUPING_KEYS:
        raise HTTPException(status_code=413, detail=f"Too many grouping keys (max {MAX_GROUPING_KEYS})")
    if any(len(k) > MAX_TAG_FIELD_LEN for k in keys):
        raise HTTPException(
            status_code=400, detail=f"grouping key too long (max {MAX_TAG_FIELD_LEN} chars)"
        )


def _validate_image_uris(image_data_uris: Any) -> None:
    if image_data_uris is None:
        return
    if not isinstance(image_data_uris, dict):
        raise HTTPException(status_code=400, detail="image_data_uris must be an object")
    if len(image_data_uris) > MAX_IMAGES:
        raise HTTPException(status_code=413, detail=f"Too many images (max {MAX_IMAGES})")
    total = 0
    for key, uri in image_data_uris.items():
        if not isinstance(key, str) or not key or len(key) > MAX_TAG_FIELD_LEN:
            raise HTTPException(status_code=400, detail="image keys must be short strings")
        if not isinstance(uri, str):
            raise HTTPException(status_code=400, detail="image values must be strings")
        if len(uri) > MAX_IMAGE_URI_CHARS:
            raise HTTPException(status_code=413, detail="image data too large")
        total += len(uri)
        if total > MAX_TOTAL_IMAGE_CHARS:
            raise HTTPException(status_code=413, detail="total image data too large")


def _validate_image_meta(image_meta: Any) -> None:
    if not image_meta:
        return
    if len(image_meta) > MAX_IMAGE_META:
        raise HTTPException(status_code=413, detail=f"Too many image_meta entries (max {MAX_IMAGE_META})")
    for m in image_meta:
        for v in m.model_dump().values():
            if v is not None and (not isinstance(v, str) or len(v) > MAX_IMAGE_META_FIELD_LEN):
                raise HTTPException(
                    status_code=400,
                    detail=f"image_meta field too long (max {MAX_IMAGE_META_FIELD_LEN} chars)",
                )


def _validate_payload(req: ReportGenerationRequest) -> None:
    _validate_evaluations(req.evaluations)
    _validate_tags(req.tags)
    _validate_grouping_keys(req.groupingKeys)
    _validate_image_uris(req.image_data_uris)
    _validate_image_meta(req.image_meta)


# ── Server-authoritative testdata ─────────────────────────────────


def _resolve_lut(lut_info: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Resolve client-supplied LUT info against the server-side LUT store.

    Returns (trusted_lut_info, age_days). The client-supplied age is never
    trusted; a LUT that cannot be resolved to a stored profile is dropped
    entirely so the report never shows unverifiable LUT data.
    """
    if not isinstance(lut_info, dict):
        return None, None

    mgr = get_lut_manager()
    entry = None

    lut_id = lut_info.get("id")
    if isinstance(lut_id, str) and lut_id:
        try:
            data = mgr.load_lut(sanitize_filename_id(lut_id))
        except ValueError:
            data = None
        if data and isinstance(data.get("metadata"), dict):
            entry = data["metadata"]

    if entry is None:
        # Older clients send the name only — resolve by exact name match
        name = lut_info.get("name")
        if isinstance(name, str) and name:
            matches = [l for l in mgr.list_luts() if l.get("name") == name]
            if len(matches) == 1:
                entry = matches[0]

    if entry is None:
        return None, None

    info = {
        "id": str(entry.get("id", "")),
        "name": str(entry.get("name", "")),
        "created_at": str(entry.get("created_at", "")),
        "pixels_per_mm": entry.get("pixels_per_mm", 0),
        "patch_count": entry.get("patch_count", 0),
        "mean_delta_e00": entry.get("mean_delta_e00", 0),
    }

    age_days: Optional[float] = None
    created_raw = entry.get("created_at")
    if isinstance(created_raw, str) and created_raw:
        try:
            age_days = max(
                0.0,
                (datetime.now() - datetime.fromisoformat(created_raw)).total_seconds() / 86400.0,
            )
        except ValueError:
            age_days = None

    return info, age_days


def _resolve_image_meta_luts(
    image_meta: Optional[List[ImageMeta]],
) -> Optional[List[ImageMeta]]:
    """Resolve each entry's ``lutId`` to a server-trusted LUT name.

    The client may supply any id; only a LUT that exists in the server store
    yields a name, so the report never shows an unverifiable LUT. Runs without
    a LUT (or with an unresolvable one) get ``lutName = None``.
    """
    if not image_meta:
        return image_meta
    mgr = get_lut_manager()
    cache: Dict[str, Optional[str]] = {}
    for m in image_meta:
        if not m.lutId:
            continue
        if m.lutId not in cache:
            try:
                data = mgr.load_lut(sanitize_filename_id(m.lutId))
            except ValueError:
                data = None
            meta = (data or {}).get("metadata", {})
            name = meta.get("name") if isinstance(meta, dict) else None
            cache[m.lutId] = str(name) if isinstance(name, str) and name else None
        m.lutName = cache[m.lutId]
    return image_meta


def _harden_testdata(
    testdata: Optional[TestdataValues], current_user: Optional[str]
) -> Optional[TestdataValues]:
    """Make testdata server-authoritative before it reaches the report.

    - operator: always the authenticated user (client value discarded)
    - date: must be a valid, non-future date (else server date)
    - lutInfo / lutAgeDays: resolved from the server-side LUT store
    - free-text fields: length-capped
    """
    if testdata is None:
        return None
    td = testdata.model_copy(deep=True)

    if current_user:
        td.operator = current_user[:MAX_META_FIELD_LEN]

    today = datetime.now(timezone.utc).date()
    parsed_date = None
    if td.date_:
        try:
            parsed_date = datetime.strptime(td.date_[:10], "%Y-%m-%d").date()
        except ValueError:
            parsed_date = None
    td.date_ = td.date_[:10] if (parsed_date and parsed_date <= today) else today.isoformat()

    td.device = (td.device or "")[:MAX_META_FIELD_LEN] or None
    td.testType = (td.testType or "")[:MAX_META_FIELD_LEN] or None
    if td.names:
        td.names = [str(n)[:MAX_NAME_LEN] for n in td.names[:MAX_NAMES]]
    else:
        td.names = None

    td.lutInfo, td.lutAgeDays = _resolve_lut(td.lutInfo)
    return td


# ── Template CRUD ─────────────────────────────────────────────────


@router.get("/templates")
async def list_templates() -> Dict[str, List[ReportTemplate]]:
    """List all available report templates."""
    manager = get_template_manager()
    templates = manager.load_all_templates()
    return {"templates": templates}


@router.get("/templates/{template_id}")
async def get_template(template_id: str) -> Dict[str, Optional[ReportTemplate]]:
    """Get a single report template by ID."""
    manager = get_template_manager()
    template = manager.load_template(template_id)
    if template is None:
        raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found")
    return {"template": template}


@router.post("/templates", status_code=201)
async def create_template(template: ReportTemplate) -> Dict[str, ReportTemplate]:
    """Save a new report template."""
    manager = get_template_manager()
    existing = manager.load_template(template.id)
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Template '{template.id}' already exists")
    success = manager.save_template(template)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save template")
    return {"template": template}


@router.put("/templates/{template_id}")
async def update_template(
    template_id: str, template: ReportTemplate
) -> Dict[str, ReportTemplate]:
    """Update an existing report template."""
    if template.id != template_id:
        raise HTTPException(status_code=400, detail="Template ID in body must match URL")
    manager = get_template_manager()
    existing = manager.load_template(template_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found")
    success = manager.save_template(template)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save template")
    return {"template": template}


@router.delete("/templates/{template_id}")
async def delete_template(template_id: str) -> Dict[str, str]:
    """Delete a report template."""
    manager = get_template_manager()
    if not manager.delete_template(template_id):
        raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found")
    return {"message": f"Template '{template_id}' deleted"}


# ── Session Persistence ───────────────────────────────────────────


def _require_user(request: Request) -> str:
    """Authenticated username (the auth middleware already enforces this)."""
    user = get_current_user_from_cookies(dict(request.cookies))
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


@router.post("/sessions", status_code=201)
async def save_session(data: Dict[str, Any], request: Request) -> Dict[str, str]:
    """Save collected evaluation data as a session for later report generation."""
    user = _require_user(request)
    session_id = data.get("sessionId")
    if session_id is None:
        session_id = f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    if not isinstance(session_id, str) or not session_id or len(session_id) > MAX_SESSION_ID_LEN:
        raise HTTPException(status_code=400, detail="Invalid sessionId")
    try:
        sanitize_filename_id(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid sessionId")

    evaluations = data.get("evaluations", [])
    tags = data.get("tags")
    testdata = data.get("testdata")
    grouping_keys = data.get("groupingKeys")

    # Validate before persisting — sessions are later loaded into reports
    _validate_evaluations(evaluations)
    _validate_tags(tags)
    _validate_grouping_keys(grouping_keys)
    if testdata is not None:
        if not isinstance(testdata, dict):
            raise HTTPException(status_code=400, detail="testdata must be an object")
        try:
            TestdataValues(**testdata)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid testdata")

    manager = get_session_manager()
    success = manager.save_session(
        user=user,
        session_id=session_id,
        evaluations=evaluations,
        tags=tags,
        testdata=testdata,
        grouping_keys=grouping_keys,
    )
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save session")
    return {"sessionId": session_id}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, request: Request) -> Dict[str, Any]:
    """Get a saved session by ID (owner only)."""
    user = _require_user(request)
    manager = get_session_manager()
    try:
        session = manager.load_session(user, session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session ID")
    if session is None:
        # 404 for both missing and other users' sessions (no existence leak)
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return session


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> Dict[str, str]:
    """Delete a saved session (owner only)."""
    user = _require_user(request)
    manager = get_session_manager()
    try:
        deleted = manager.delete_session(user, session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session ID")
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"message": f"Session '{session_id}' deleted"}


# ── Report Generation ─────────────────────────────────────────────


def _group_evaluations_by_run(
    evaluations: List[Dict[str, Any]],
) -> Tuple[Dict[tuple, List[Dict[str, Any]]], List[tuple]]:
    """Group verified evaluations by run (source image + overlay settings).

    Returns (runs, order) where runs maps a key tuple to its evaluations and
    order preserves first-seen run order.
    """
    runs: Dict[tuple, List[Dict[str, Any]]] = {}
    order: List[tuple] = []
    for ev in evaluations:
        m = ev.get("measurement") or {}
        key = (
            m.get("run_id") or "",
            m.get("image_path"), m.get("width"), m.get("height"), m.get("max_mp"),
            m.get("overlay_mode", "avg_rgb"), m.get("overlay_opacity", 0.5),
            m.get("show_corrected", False), m.get("label_variable", "L*"),
            m.get("lut_id"), m.get("class_config"),
        )
        if key not in runs:
            runs[key] = []
            order.append(key)
        runs[key].append(ev)
    return runs, order


def _render_run_images(
    evaluations: List[Dict[str, Any]],
    run_detections: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, str]:
    """Render run images server-side.

    Groups evaluations by run (source image + overlay settings) and renders
    each run's variants once. Returns {<run_label>_<variant>: data_uri}.
    """
    runs, order = _group_evaluations_by_run(evaluations)

    uris: Dict[str, str] = {}
    for key in order:
        evs = runs[key]
        dets = (run_detections or {}).get(key[0]) if key[0] else None
        result = render_run_images(evs[0].get("measurement") or {}, evs, dets)
        for k, v in result.items():
            target, n = k, 2
            while target in uris:
                target = f"{k}_{n}"
                n += 1
            uris[target] = v
    return uris


def _build_groups_from_request(req: ReportGenerationRequest) -> List[ReportGroup]:
    """Build report groups from the generation request data."""
    if not req.groupingKeys or len(req.groupingKeys) == 0:
        all_evals = req.evaluations
        return [
            ReportGroup(
                id="all",
                label="All Objects",
                tags={},
                evaluation_ids=[str(e.get("object_id", "")) for e in all_evals],
                evaluations=all_evals,
                detections=[],
            )
        ]

    tag_map = {}
    if req.tags:
        for t in req.tags:
            tag_map.setdefault(t.key, []).append(t.value)

    groups_dict: Dict[str, ReportGroup] = {}
    for i, ev in enumerate(req.evaluations):
        obj_id = str(ev.get("object_id", f"obj_{i}"))
        key_parts = []
        tags_record = {}
        for k in req.groupingKeys:
            vals = tag_map.get(k, [])
            val = vals[i] if i < len(vals) else "(none)"
            key_parts.append(val)
            tags_record[k] = val

        group_key = "|".join(key_parts)
        label = " / ".join(f"{k}: {tags_record[k]}" for k in req.groupingKeys)

        if group_key not in groups_dict:
            groups_dict[group_key] = ReportGroup(
                id=group_key,
                label=label,
                tags=tags_record,
                evaluation_ids=[],
                evaluations=[],
                detections=[],
            )
        groups_dict[group_key].evaluation_ids.append(obj_id)
        groups_dict[group_key].evaluations.append(ev)

    return list(groups_dict.values())


@router.post("/generate", status_code=201)
async def generate_report(req: ReportGenerationRequest, request: Request):
    """Generate a report from template + session data."""
    current_user = get_current_user_from_cookies(dict(request.cookies))

    manager = get_template_manager()
    template = manager.load_template(req.templateId)
    if template is None:
        raise HTTPException(status_code=404, detail=f"Template '{req.templateId}' not found")

    # If useSessionId, fetch evaluations from saved session storage (owner only)
    if req.useSessionId and req.sessionId:
        try:
            sanitize_filename_id(req.sessionId)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid session ID")
        session_mgr = get_session_manager()
        session_data = session_mgr.load_session(current_user or "", req.sessionId)
        if session_data is None:
            # 404 for both missing and other users' sessions (no existence leak)
            raise HTTPException(status_code=404, detail=f"Session '{req.sessionId}' not found")
        # Override inline data with session data
        req.evaluations = session_data.get("evaluations", [])
        if not req.tags:
            tags_raw = session_data.get("tags", [])
            _validate_tags(tags_raw)
            req.tags = [ReportTag(**t) for t in tags_raw] if tags_raw else None
        if not req.testdata and session_data.get("testdata"):
            td_raw = session_data["testdata"]
            if not isinstance(td_raw, dict):
                raise HTTPException(status_code=400, detail="Session testdata is invalid")
            try:
                req.testdata = TestdataValues(**td_raw)
            except Exception:
                raise HTTPException(status_code=400, detail="Session testdata is invalid")

    # Reject oversized/malformed payloads (applies to inline AND session data)
    _validate_payload(req)

    # Server-side measurement verification: recompute every segment's values
    # (avg_lab/avg_hsl/area/classification) from the stored source image.
    # Client-supplied measurement values are replaced, never trusted.
    if req.evaluations:
        try:
            verify_evaluations(req.evaluations)
            # Server-side image rendering: run images (original + evaluated
            # overlays, fills and labels) are rendered from the stored image
            # and verified values. Client-supplied images are never used.
            req.run_detections = sanitize_run_detections(req.run_detections)
            req.image_data_uris = _render_run_images(req.evaluations, req.run_detections)
        except MeasurementError as e:
            raise HTTPException(status_code=400, detail=f"Measurement verification failed: {e}")

    # Make testdata server-authoritative (operator, LUT identity + age, date)
    req.testdata = _harden_testdata(req.testdata, current_user)

    # Resolve per-run LUT ids to trusted names (traceability "LUT" column).
    req.image_meta = _resolve_image_meta_luts(req.image_meta)

    groups = _build_groups_from_request(req)

    generator = PdfGenerator()
    result = generator.generate(
        template=template,
        groups=groups,
        testdata=req.testdata,
        image_data_uris=req.image_data_uris,
        image_meta=req.image_meta,
    )

    now = datetime.now(timezone.utc).isoformat()

    gen_result = ReportGenerationResult(
        reportId=result["report_id"],
        format="html",
        generatedAt=now,
        downloadUrl=f"/api/v1/reports/download/{result['report_id']}",
        previewUrl=f"/api/v1/reports/preview/{result['report_id']}",
    )

    return {
        "result": gen_result,
        "html_path": result["html_path"],
    }


def _run_display_label(m: Dict[str, Any], evaluations: List[Dict[str, Any]]) -> str:
    """Sanitized per-run folder name (mirrors the report image keying)."""
    from reports.image_render import _run_key_label
    from reports.statistics import evaluation_run_tags

    run_tags = evaluation_run_tags(evaluations[0]) if evaluations else []
    display = (
        " ".join(f"{k}:{v}" for k, v in run_tags)
        if run_tags
        else (m.get("run_label") or "")
    )
    return _run_key_label(display)


def _unique_name(used: set, base: str) -> str:
    """Return ``base`` or ``base_2``/``base_3``… if the name is taken."""
    if base not in used:
        used.add(base)
        return base
    stem, dot, ext = base.rpartition(".")
    stem = stem if dot else base
    ext = f".{ext}" if dot else ""
    n = 2
    while f"{stem}_{n}{ext}" in used:
        n += 1
    name = f"{stem}_{n}{ext}"
    used.add(name)
    return name


@router.post("/data-package")
def generate_data_package(req: DataPackageRequest, request: Request):
    """Build a ZIP data package of the verified measurements.

    Reuses the report payload: every evaluation is re-verified from the stored
    source image (client values never trusted), then bundled as
    originals/ (true raw source), corrected/ (LUT-corrected), overlays/
    (full-resolution labeled + unlabeled renders), lut/ (profile + calibration
    chart image), measurements/ (CSV) and a manifest.json.
    """
    import io
    import json
    import zipfile

    import cv2

    from common.security import AllowedPathValidator, get_uploads_dir
    from calibration.colorchecker_calibrator import apply_lut_to_image
    from reports.csv_export import build_measurements_csv
    from reports.image_render import render_run_image_bytes

    current_user = get_current_user_from_cookies(dict(request.cookies))
    _validate_payload(req)

    # Server-side verification (recompute all values from the stored image).
    if req.evaluations:
        try:
            verify_evaluations(req.evaluations)
        except MeasurementError as e:
            raise HTTPException(
                status_code=400, detail=f"Measurement verification failed: {e}"
            )
        req.run_detections = sanitize_run_detections(req.run_detections)
    verified = req.evaluations

    if not verified:
        raise HTTPException(status_code=400, detail="No evaluations to package.")

    runs, order = _group_evaluations_by_run(verified)
    uploads = get_uploads_dir()
    validator = AllowedPathValidator(uploads)
    lut_mgr = get_lut_manager()

    inc = req.include
    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)
    files: List[str] = []
    used_names: set = set()
    run_manifest: List[Dict[str, Any]] = []
    lut_ids: List[str] = []

    def add(arcname: str, data: Any) -> str:
        zf.writestr(arcname, data)
        files.append(arcname)
        return arcname

    for key in order:
        evs = runs[key]
        m = evs[0].get("measurement") or {}
        run_id = m.get("run_id") or ""
        dets = (req.run_detections or {}).get(run_id) if run_id else None
        image_path = m.get("image_path")
        lut_id = m.get("lut_id")
        lut_applied = bool(m.get("lut_applied_to_image"))

        if lut_id and lut_id not in lut_ids:
            lut_ids.append(lut_id)

        run_key = _run_display_label(m, evs)
        entry: Dict[str, Any] = {
            "run_id": run_id,
            "run_label": m.get("run_label") or "",
            "image_path": image_path,
            "width": m.get("width"),
            "height": m.get("height"),
            "lut_id": lut_id,
            "lut_applied_to_image": lut_applied,
            "objects": len(evs),
        }

        # ── Original (true raw source) + corrected image ───────────────
        original_bytes = None
        corrected_bytes = None
        original_source = "missing"
        try:
            stored = validator.validate(image_path)
        except (ValueError, TypeError):
            stored = None
        if stored is not None and stored.is_file():
            # Resolve the raw original. When the LUT was baked into the pixels
            # (lut_applied_to_image) the stored file is the converted
            # ``{stem}__lut_{id}.png``; the raw original is the sibling with the
            # LUT suffix stripped.
            original_path = stored
            if lut_applied and lut_id:
                try:
                    suffix = f"__lut_{sanitize_filename_id(lut_id)}"
                except ValueError:
                    suffix = None
                if suffix and stored.stem.endswith(suffix):
                    orig_stem = stored.stem[: -len(suffix)]
                    candidates = sorted(
                        c for c in stored.parent.glob(f"{orig_stem}.*")
                        if "__lut_" not in c.name and c.is_file()
                    )
                    if candidates:
                        original_path = candidates[0]

            original_bytes = original_path.read_bytes()
            if lut_applied:
                original_source = (
                    "raw_sibling" if original_path != stored else "converted_fallback"
                )
            else:
                original_source = "raw"

            if inc.corrected and lut_id:
                if lut_applied:
                    corrected_bytes = stored.read_bytes()
                else:
                    data = lut_mgr.load_lut(lut_id)
                    lut = (data or {}).get("lut")
                    if isinstance(lut, dict) and lut.get("deltas"):
                        img = cv2.imread(str(original_path))
                        if img is not None:
                            converted = apply_lut_to_image(img, lut)
                            ok, enc = cv2.imencode(".png", converted)
                            if ok:
                                corrected_bytes = enc.tobytes()

        if inc.originals and original_bytes is not None:
            fname = _unique_name(used_names, f"{run_key}{original_path.suffix}")
            entry["original"] = add(f"originals/{fname}", original_bytes)

        if corrected_bytes is not None:
            fname = _unique_name(used_names, f"{run_key}.png")
            entry["corrected"] = add(f"corrected/{fname}", corrected_bytes)

        entry["original_source"] = original_source

        # ── Overlays (full-resolution renders) ─────────────────────────
        want_labeled = inc.overlays_labeled
        want_unlabeled = inc.overlays_unlabeled
        if (want_labeled or want_unlabeled) and stored is not None:
            try:
                rendered = render_run_image_bytes(m, evs, dets, max_width=None)
                label = next(
                    (k[: -len("_original")] for k in rendered if k.endswith("_original")),
                    run_key,
                )
                if want_labeled:
                    data = rendered.get(f"{label}_evaluated_labeled")
                    if data:
                        fname = _unique_name(used_names, f"{label}_labeled.png")
                        entry["overlay_labeled"] = add(f"overlays/{fname}", data)
                if want_unlabeled:
                    data = rendered.get(f"{label}_evaluated_unlabeled")
                    if data:
                        fname = _unique_name(used_names, f"{label}_unlabeled.png")
                        entry["overlay_unlabeled"] = add(f"overlays/{fname}", data)
            except Exception:
                # Overlays are best-effort; a render failure shouldn't drop
                # the whole package.
                entry["overlay_error"] = True

        run_manifest.append(entry)

    # ── LUT profiles + calibration chart images ───────────────────────
    lut_manifest: List[Dict[str, Any]] = []
    if inc.lut:
        for lid in lut_ids:
            data = lut_mgr.load_lut(lid)
            if not data:
                continue
            meta = data.get("metadata", {})
            arc = add(f"lut/{lid}.json", json.dumps(data, indent=2))
            item: Dict[str, Any] = {
                "id": lid,
                "name": meta.get("name", lid),
                "created_at": meta.get("created_at", ""),
                "pixels_per_mm": meta.get("pixels_per_mm", 0),
                "patch_count": meta.get("patch_count", 0),
                "mean_delta_e00": meta.get("mean_delta_e00", 0),
                "profile": arc,
            }
            chart = lut_mgr.get_lut_chart_image(lid)
            if chart is not None:
                item["chart_image"] = add(
                    f"lut/{chart.name}", chart.read_bytes()
                )
            lut_manifest.append(item)

    # ── Measurements CSV ──────────────────────────────────────────────
    if inc.csv:
        add(
            "measurements/measurements.csv",
            build_measurements_csv(verified, req.run_detections),
        )

    # ── Manifest ──────────────────────────────────────────────────────
    files.append("manifest.json")  # include itself in the file listing
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": run_manifest,
        "luts": lut_manifest,
        "testdata": (
            _harden_testdata(req.testdata, current_user).model_dump()
            if req.testdata is not None else None
        ),
        "settings": req.settings,
        "include": inc.model_dump(),
        "files": files,
    }
    zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    zf.close()
    buf.seek(0)

    filename = f"data_package_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/download/{report_id}")
async def download_report(report_id: str):
    """Download report as HTML (opens in browser for print-to-PDF)."""
    safe_id = sanitize_filename_id(report_id)
    html_path = REPORTS_DIR / f"{safe_id}.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    return FileResponse(
        str(html_path),
        media_type="text/html",
    )


@router.get("/preview/{report_id}")
async def preview_report(report_id: str):
    """Preview a generated report as HTML."""
    safe_id = sanitize_filename_id(report_id)
    html_path = REPORTS_DIR / f"{safe_id}.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    return FileResponse(
        str(html_path),
        media_type="text/html",
    )
