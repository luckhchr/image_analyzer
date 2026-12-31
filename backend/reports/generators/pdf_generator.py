"""
Report generator using Jinja2 → HTML output.
PDF is produced by browser print-to-PDF from the generated HTML — single rendering path, zero drift.
"""

from __future__ import annotations

import base64
import html as _html
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader

from ..models import (
    DerivedExpression,
    GroupStatistics,
    ImageMeta,
    ObjectStatistics,
    ReportGroup,
    ReportTemplate,
    TestdataValues,
)
from ..statistics import (
    compute_all_statistics,
    compute_section_histograms,
    evaluation_run_tag_string,
)


def _esc(value: Any) -> str:
    """HTML-escape a value for safe interpolation into report fragments.

    Section fragments are built with f-strings and rendered via ``|safe`` in the
    Jinja template, so every client-derived value must be escaped here.
    """
    return _html.escape(str(value), quote=True)


def _is_safe_image_uri(uri: Any) -> bool:
    """Only allow data-URI images (base64) — blocks javascript:/external URLs."""
    return isinstance(uri, str) and uri.startswith("data:image/")


# ── Histogram chart (mirrors frontend HistogramChart / colormap.ts) ──

# Viridis anchors — identical table to frontend/src/utils/colormap.ts
_VIRIDIS = [
    (68, 1, 84), (72, 35, 116), (64, 67, 135), (52, 94, 141), (41, 120, 142),
    (32, 144, 140), (34, 167, 132), (68, 190, 112), (121, 209, 81),
    (189, 222, 38), (253, 231, 37),
]


def _viridis_hex(t: float) -> str:
    """Port of interpolateViridis + rgbToHex from colormap.ts."""
    t = max(0.0, min(1.0, t))
    idx = t * (len(_VIRIDIS) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(_VIRIDIS) - 1)
    frac = idx - lo
    c0 = _VIRIDIS[lo]
    c1 = _VIRIDIS[hi]
    r = round(c0[0] + (c1[0] - c0[0]) * frac)
    g = round(c0[1] + (c1[1] - c0[1]) * frac)
    b = round(c0[2] + (c1[2] - c0[2]) * frac)
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def _histogram_svg(bins: List[Dict[str, Any]], categorical: bool = False) -> str:
    """Inline SVG bar chart with the same geometry as HistogramChart.tsx
    (viewBox 1000x230, count labels for <=40 bins).

    Numeric bins use a viridis value-mapped color + a min/max axis. Categorical
    bins (one per category, e.g. one bar per Shade) use a single color and one
    label per category on the axis.
    """
    if not bins:
        return ""
    max_count = max(b["count"] for b in bins)
    chart_height = 200
    # Top padding so the count label above the tallest bar is not clipped, and
    # bottom padding for the axis / category labels (matches HistogramChart.tsx).
    top_pad = 18
    bottom_pad = 18
    baseline = top_pad + chart_height
    view_height = baseline + bottom_pad
    bar_gap = 1
    view_width = 1000
    n = len(bins)
    bar_width = (view_width - bar_gap * (n + 1)) / n
    min_val = bins[0]["low"] if not categorical else 0.0
    max_val = bins[-1]["high"] if not categorical else 0.0

    parts = [
        f'<svg viewBox="0 0 {view_width} {view_height}" '
        f'preserveAspectRatio="xMidYMid meet" style="display:block;width:100%;height:auto;">'
    ]
    for i, b in enumerate(bins):
        bar_h = (b["count"] / max_count) * chart_height if max_count > 0 else 0
        x = bar_gap + i * (bar_width + bar_gap)
        y = baseline - bar_h
        if categorical:
            color = "#4f9cf9"
        else:
            t = (b["low"] - min_val) / (max_val - min_val) if max_val != min_val else 0.0
            color = _viridis_hex(t)
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_h:.2f}" '
            f'fill="{color}" stroke="rgba(255,255,255,0.3)" stroke-width="0.5"/>'
        )
        if n <= 40 and b["count"] > 0:
            parts.append(
                f'<text x="{x + bar_width / 2:.2f}" y="{y - 5:.2f}" fill="#ccc" '
                f'font-size="12" text-anchor="middle">{b["count"]}</text>'
            )
        if categorical and n <= 40:
            parts.append(
                f'<text x="{x + bar_width / 2:.2f}" y="{baseline + 14}" fill="#bbb" '
                f'font-size="12" text-anchor="middle">{_esc(str(b.get("label", "")))}</text>'
            )
    parts.append(
        f'<line x1="{bar_gap}" y1="{baseline}" x2="{view_width - bar_gap}" '
        f'y2="{baseline}" stroke="#666" stroke-width="1"/>'
    )
    if not categorical:
        parts.append(
            f'<text x="{bar_gap}" y="{baseline + 14}" fill="#bbb" font-size="11">'
            f'{min_val:.1f}</text>'
        )
        parts.append(
            f'<text x="{view_width - bar_gap}" y="{baseline + 14}" fill="#bbb" '
            f'font-size="11" text-anchor="end">{max_val:.1f}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _format_caption(key: str) -> str:
    """Format image key into readable caption for reports."""
    # Normalize underscores to spaces, but keep obj_N together
    text = key.replace("_", " ")

    # Split into parts
    parts = text.lower().split()

    # Variant labels (must check multi-word variants first)
    variant_map = {
        'evaluated labeled': 'Evaluated (Labeled)',
        'evaluated unlabeled': 'Evaluated (Unlabeled)',
        'original': 'Original',
    }

    label_parts = []
    variant_part = None

    for i, part in enumerate(parts):
        # Check 2-word variants first
        if i < len(parts) - 1:
            two_word = f'{part} {parts[i+1]}'
            if two_word in variant_map:
                variant_part = variant_map[two_word]
                label_parts.extend(parts[:i])
                break
        # Check single word variants
        if part in variant_map:
            variant_part = variant_map[part]
            label_parts.extend(parts[:i])
            break

    # Common compound words to split
    compound_splits = {
        'sidetop': 'side top',
        'sidebottom': 'side bottom',
        'frontleft': 'front left',
        'frontright': 'front right',
        'backleft': 'back left',
        'backright': 'back right',
        'topleft': 'top left',
        'topright': 'top right',
        'bottomleft': 'bottom left',
        'bottomright': 'bottom right',
    }

    # Clean up label parts
    cleaned = []
    i = 0
    while i < len(label_parts):
        p = label_parts[i]
        # Skip "run" keyword
        if p == 'run':
            i += 1
            continue
        # Convert obj N to ID N+1 (1-based) - handle split "obj" "N" pattern
        if p == 'obj' and i + 1 < len(label_parts):
            try:
                num = int(label_parts[i+1]) + 1
                cleaned.append(f'ID {num}')
                i += 2
                continue
            except ValueError:
                pass
        # Split compound words
        if p in compound_splits:
            for word in compound_splits[p].split():
                spaced = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', word)
                cleaned.append(spaced.capitalize())
            i += 1
            continue
        # Insert space between letters and digits: "Tray1" -> "Tray 1"
        spaced = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', p)
        # Capitalize each word
        cleaned.append(spaced.capitalize())
        i += 1

    label = ' '.join(cleaned)
    if variant_part:
        return f'{label} \u2014 {variant_part}' if label else variant_part
    return label.title() if label else text.title()


def _format_object_id(object_id: str) -> str:
    """Format object ID for display.

    Handles formats: obj_N, runM_obj_N, or already formatted IDs.
    Always displays as 'ID N+1' (1-based).
    """
    # Handle run-prefixed IDs from collected entries: run0_obj_3 -> ID 4
    m = re.match(r'^run\d+_obj_(\d+)$', object_id.lower())
    if not m:
        # Standard format: obj_N -> ID N+1
        m = re.match(r'^obj_(\d+)$', object_id.lower())
    if m:
        return f'ID {int(m.group(1)) + 1}'
    # Already formatted or other format
    return object_id.replace('_', ' ').title()


def _filter_by_variants(
    image_data_uris: Dict[str, str], variants: Optional[List[str]]
) -> Dict[str, str]:
    """Filter images to only include those matching the specified variants."""
    if not variants:
        return image_data_uris

    # Normalize variant names for comparison
    allowed = {v.lower().replace(" ", "_") for v in variants}
    filtered = {}
    for key, uri in image_data_uris.items():
        key_lower = key.lower()
        # Check if any variant appears in the key
        for var in allowed:
            if var in key_lower:
                filtered[key] = uri
                break
    return filtered


TEMPLATES_DIR = Path(__file__).parent.parent / "templates" / "html"
OUTPUT_DIR = Path(__file__).parent.parent.parent.parent / "data" / "reports"


class PdfGenerator:
    """Generates PDF reports from templates and evaluation data."""

    def __init__(self):
        self._env = Environment(
            loader=FileSystemLoader(str(TEMPLATES_DIR)),
            autoescape=True,
        )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        template: ReportTemplate,
        groups: List[ReportGroup],
        testdata: Optional[TestdataValues] = None,
        image_data_uris: Optional[Dict[str, str]] = None,
        image_meta: Optional[List[ImageMeta]] = None,
    ) -> Dict[str, Any]:
        """Generate a full PDF report via HTML → WeasyPrint."""
        sections = self._parse_sections(template)
        variables = self._collect_variables(sections)

        stat_scope = sections.get("statistics", {}).get("scope", "both")

        stats_result = compute_all_statistics(
            groups=groups,
            variables=variables,
            scope=stat_scope,
            derived_expressions=sections.get("statistics", {}).get("derivedExpressions"),
        )

        per_object: List[ObjectStatistics] = stats_result.get("perObject", [])
        group_level: List[GroupStatistics] = stats_result.get("groupLevel", [])

        now = datetime.now(timezone.utc)
        report_id = f"rpt_{now.strftime('%Y%m%d_%H%M%S')}_{id(self) % 10000:04d}"

        # Render HTML (same output used for both preview and print-to-PDF)
        section_fragments = self._build_section_fragments(
            template, sections, testdata, image_data_uris,
            per_object if stat_scope in ("per-object", "both") else [],
            group_level if stat_scope in ("group-level", "both") else [],
            groups,
        )

        html = self._render_html(
            report_title=template.name,
            report_subtitle=template.description or "",
            report_id=report_id,
            generated_at=now.strftime("%Y-%m-%d %H:%M UTC"),
            testdata=testdata,
            sections=sections,
            ordered_sections=[s for s in template.sections if s.visible],
            section_fragments=section_fragments,
            image_meta=image_meta or [],
        )

        html_path = OUTPUT_DIR / f"{report_id}.html"
        html_path.write_text(html, encoding="utf-8")

        return {
            "report_id": report_id,
            "pdf_path": str(html_path),  # Return HTML path (used for download)
            "html_path": str(html_path),
            "generated_at": now.isoformat(),
        }

    def _parse_sections(self, template: ReportTemplate) -> Dict[str, Any]:
        sections: Dict[str, Any] = {}
        for sec in template.sections:
            if not sec.visible:
                continue
            data = sec.model_dump(exclude={"type", "visible", "title"})
            sections[sec.type] = {**data, "title": sec.title}
        return sections

    def _collect_variables(self, sections: Dict[str, Any]) -> List[str]:
        variables: List[str] = []
        if "statistics" in sections:
            variables.extend(sections["statistics"].get("variables", []))
        if "comparison" in sections:
            for v in sections["comparison"].get("variables", []):
                if v not in variables:
                    variables.append(v)
        return variables

    def _build_section_fragments(
        self, template: ReportTemplate, sections: Dict[str, Any],
        testdata: Optional[TestdataValues], image_data_uris: Optional[Dict[str, str]],
        per_object: List[ObjectStatistics], group_level: List[GroupStatistics],
        groups: Optional[List[ReportGroup]] = None,
    ) -> Dict[str, str]:
        """Build HTML fragment for each visible section, keyed by index."""
        fragments: Dict[int, str] = {}
        idx = 0

        # Defense in depth: only embed well-formed data-URI images.
        if image_data_uris:
            image_data_uris = {
                k: v for k, v in image_data_uris.items() if _is_safe_image_uri(v)
            }

        field_map = {
            "date": ("Date", getattr(testdata, "date_", None) if testdata else None),
            "operator": ("Operator", testdata.operator if testdata else None),
            "device": ("Device", testdata.device if testdata else None),
            "test_type": ("Test Type", testdata.testType if testdata else None),
            "names": ("Names", ", ".join(testdata.names) if isinstance(testdata, object) and hasattr(testdata, 'names') and testdata.names else None),
            "lut_info": ("LUT Profile", testdata.lutInfo.get("name") if isinstance(testdata, object) and hasattr(testdata, 'lutInfo') and isinstance(testdata.lutInfo, dict) else None),
            "lut_age_days": ("LUT Age", f"{testdata.lutAgeDays:.1f} days" if isinstance(testdata, object) and hasattr(testdata, 'lutAgeDays') and testdata.lutAgeDays is not None else None),
        }

        for sec in template.sections:
            if not sec.visible:
                continue
            html = ""
            if sec.type == "testdata" and testdata:
                meta_rows = []
                fields = sec.fields if hasattr(sec, 'fields') and sec.fields else []
                for f in fields:
                    label, value = field_map.get(f, (f, None))
                    if value:
                        meta_rows.append(f'<tr><td class="label">{_esc(label)}</td><td class="value">{_esc(value)}</td></tr>')
                section_title = sec.title or "Test Information"
                html = f'<div class="section-content">'
                html += f'<h2 class="section-title">{_esc(section_title)}</h2>'
                if meta_rows:
                    html += '<table class="meta-table">' + "".join(meta_rows) + '</table>'
                html += '</div>'

            elif sec.type == "thumbnails" and image_data_uris:
                thumb_size = max(1, int(sections.get("thumbnails", {}).get("thumbnailSize") or 300))
                variants = sec.variants if hasattr(sec, 'variants') else None
                filtered = _filter_by_variants(image_data_uris, variants)
                PAGE_WIDTH_PX = 2480
                thumb_pct = round(thumb_size / PAGE_WIDTH_PX * 100, 1)
                CONTENT_WIDTH = PAGE_WIDTH_PX - 118 * 2
                gap_px = 8
                cols_per_row = max(1, int(CONTENT_WIDTH / (thumb_size + gap_px)))
                entries = list(filtered.items())
                rows_html = []
                for row_idx in range(0, len(entries), cols_per_row):
                    row_entries = entries[row_idx:row_idx + cols_per_row]
                    cards = []
                    for key, uri in row_entries:
                        caption = _esc(_format_caption(key))
                        cards.append(
                            f'<div class="thumb-card" style="width:{thumb_pct}%;min-width:{thumb_pct}%;max-width:{thumb_pct}%;">'
                            f'<img src="{_esc(uri)}" alt="{caption}" style="width:100%;aspect-ratio:4/3;object-fit:cover;background:#f3f4f6;border-radius:3px;display:block;"/>'
                            f'<div class="caption">{caption}</div></div>'
                        )
                    rows_html.append(f'<div class="thumbnails-row">' + "".join(cards) + '</div>')
                section_title = sec.title or "Thumbnails"
                html = f'<div class="section-content">'
                html += f'<h2 class="section-title">{_esc(section_title)}</h2>'
                if rows_html:
                    html += "".join(rows_html)
                html += '</div>'

            elif sec.type == "images" and image_data_uris:
                max_width = sections.get("images", {}).get("maxWidth") or 1500
                variants = sec.variants if hasattr(sec, 'variants') else None
                filtered = _filter_by_variants(image_data_uris, variants)
                PAGE_WIDTH_PX = 2480
                img_pct = round(max_width / PAGE_WIDTH_PX * 100, 1)
                blocks = []
                for key, uri in filtered.items():
                    caption = _esc(_format_caption(key))
                    blocks.append(
                        f'<div class="image-block">'
                        f'<img src="{_esc(uri)}" alt="{caption}" style="width:{img_pct}%;"/>'
                        f'<div class="caption">{caption}</div></div>'
                    )
                section_title = sec.title or "High Resolution Images"
                html = f'<div class="section-content">'
                html += f'<h2 class="section-title">{_esc(section_title)}</h2>'
                if blocks:
                    html += "".join(blocks)
                html += '</div>'

            elif sec.type == "statistics":
                scope = sections.get("statistics", {}).get("scope", "both")
                # Match PreviewPanel columns: Variable | Count | Mean | Min | Max | Std Dev
                stats_header = '<tr><th>Variable</th><th class="num">Count</th><th class="num">Mean</th><th class="num">Min</th><th class="num">Max</th><th class="num">Std Dev</th></tr>'

                # object_id -> run tag string (e.g. "side: top") so objects with
                # the same ID from different collected runs stay distinguishable.
                run_tag_by_object: Dict[str, str] = {}
                for group in (groups or []):
                    for ev in group.evaluations:
                        oid_key = str(ev.get("object_id", ""))
                        if oid_key:
                            tag_str = evaluation_run_tag_string(ev)
                            if tag_str and oid_key not in run_tag_by_object:
                                run_tag_by_object[oid_key] = tag_str

                # Always render the section title (matches PreviewPanel)
                html = f'<div class="section-content">'
                html += f'<h2 class="section-title">{_esc(sec.title or "Statistics")}</h2>'

                has_data = False

                # Per-object stats
                if per_object and scope in ("both", "per-object"):
                    for obj in per_object:
                        oid = _esc(_format_object_id(obj.objectId))
                        tag_str = run_tag_by_object.get(str(obj.objectId), "")
                        tag_suffix = f' ({_esc(tag_str)})' if tag_str else ''
                        rows = []
                        for s in obj.stats:
                            if s.mostFrequent is not None:
                                # Categorical variable (e.g. classification): show the mode
                                mean_val, min_val, max_val, std_val = s.mostFrequent, '', '', '0.00'
                            else:
                                mean_val = s.mean if isinstance(s.mean, str) else f'{s.mean:.2f}'
                                min_val = s.min if isinstance(s.min, str) else f'{s.min:.2f}'
                                max_val = s.max if isinstance(s.max, str) else f'{s.max:.2f}'
                                std_val = '' if isinstance(s.stdDev, str) else f'{s.stdDev:.2f}'
                            rows.append(
                                f'<tr><td>{_esc(s.variable)}</td>'
                                f'<td class="num">{s.count}</td>'
                                f'<td class="num">{_esc(mean_val)}</td>'
                                f'<td class="num">{_esc(min_val)}</td>'
                                f'<td class="num">{_esc(max_val)}</td>'
                                f'<td class="num">{_esc(std_val)}</td></tr>'
                            )
                        html += (
                            f'<div class="obj-block">'
                            f'<div class="obj-label">Object: {oid}{tag_suffix}</div>'
                            f'<table class="stats-table"><thead>{stats_header}</thead><tbody>'
                            + "".join(rows) + '</tbody></table>'
                        )
                        if obj.derived:
                            drows = [f'<tr><td>{_esc(d.label)}</td><td class="num">{d.value:.2f}</td></tr>' for d in obj.derived]
                            html += '<h3 style="font-size:10pt;margin:8px 0 4px;color:#374151;">Derived Metrics</h3>'
                            html += f'<table class="stats-table"><thead><tr><th>Metric</th><th class="num">Value</th></tr></thead><tbody>{"".join(drows)}</tbody></table>'
                        html += '</div>'
                        has_data = True

                # Group-level stats
                if group_level and scope in ("both", "group-level"):
                    for grp in group_level:
                        rows = []
                        for s in grp.stats:
                            if s.mostFrequent is not None:
                                # Categorical variable (e.g. classification): show the mode
                                mean_val, min_val, max_val, std_val = s.mostFrequent, '', '', '0.00'
                            else:
                                mean_val = s.mean if isinstance(s.mean, str) else f'{s.mean:.2f}'
                                min_val = s.min if isinstance(s.min, str) else f'{s.min:.2f}'
                                max_val = s.max if isinstance(s.max, str) else f'{s.max:.2f}'
                                std_val = '' if isinstance(s.stdDev, str) else f'{s.stdDev:.2f}'
                            rows.append(
                                f'<tr><td>{_esc(s.variable)}</td>'
                                f'<td class="num">{s.count}</td>'
                                f'<td class="num">{_esc(mean_val)}</td>'
                                f'<td class="num">{_esc(min_val)}</td>'
                                f'<td class="num">{_esc(max_val)}</td>'
                                f'<td class="num">{_esc(std_val)}</td></tr>'
                            )
                        html += (
                            f'<div class="obj-block">'
                            f'<div class="obj-label">{_esc(grp.groupLabel)}</div>'
                            f'<table class="stats-table"><thead>{stats_header}</thead><tbody>'
                            + "".join(rows) + '</tbody></table>'
                        )
                        if grp.derived:
                            drows = [f'<tr><td>{_esc(d.label)}</td><td class="num">{d.value:.2f}</td></tr>' for d in grp.derived]
                            html += '<h3 style="font-size:10pt;margin:8px 0 4px;color:#374151;">Derived Metrics</h3>'
                            html += f'<table class="stats-table"><thead><tr><th>Metric</th><th class="num">Value</th></tr></thead><tbody>{"".join(drows)}</tbody></table>'
                        html += '</div>'
                        has_data = True

                # Show placeholder when no data (matches PreviewPanel behavior)
                if not has_data:
                    html += '<div class="placeholder-box">No evaluation data available for statistics</div>'
                html += '</div>'

            elif sec.type == "comparison":
                html = (
                    f'<div class="section-content">'
                    f'<h2 class="section-title">{_esc(sec.title or "Comparison")}</h2>'
                    '<div class="placeholder-box">Cross-group comparison preview requires real session data</div></div>'
                )

            elif sec.type == "histogram":
                hcfg = sections.get("histogram", {})
                variable = hcfg.get("variable", "L*")
                scope = hcfg.get("scope", "aggregated")
                try:
                    bin_count = max(5, min(100, int(hcfg.get("binCount") or 30)))
                except (TypeError, ValueError):
                    bin_count = 30
                hist_data = compute_section_histograms(groups or [], variable, scope, bin_count)

                html = f'<div class="section-content">'
                html += f'<h2 class="section-title">{_esc(sec.title or "Histogram")}</h2>'
                if not hist_data:
                    html += '<div class="placeholder-box">No evaluation data available for histogram</div>'
                else:
                    for item in hist_data:
                        if item.get("objectId"):
                            tag_str = item.get("tagLabel") or ""
                            tag_suffix = f' ({_esc(tag_str)})' if tag_str else ''
                            chart_label = f'Object: {_esc(_format_object_id(item["objectId"]))}{tag_suffix} ({_esc(variable)})'
                        else:
                            # Group aggregate ("All Objects") or per-collected-run chart
                            chart_label = f'{_esc(item["label"])} ({_esc(variable)})'
                        html += (
                            f'<div class="obj-block" style="margin-bottom:10px;">'
                            f'<div class="obj-label">{chart_label}</div>'
                            f'<div style="max-width:1000px;">{_histogram_svg(item["bins"], categorical=item.get("categorical", False))}</div>'
                            f'</div>'
                        )
                html += '</div>'

            if html:
                # Wrap each section in a page-break-aware container
                sec_type_class = f"section-{sec.type}"
                fragments[idx] = f'<div class="report-section {sec_type_class}">{html}</div>'
                idx += 1

        return fragments

    def _render_html(self, **kwargs: Any) -> str:
        tmpl = self._env.get_template("default.html.j2")
        return tmpl.render(**kwargs)


def image_to_data_uri(image_path: Path, mime_type: str = "image/png") -> str:
    """Convert an image file to a data URI for embedding in HTML."""
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{b64}"
