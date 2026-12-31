"""
Tests for the report histogram building block.

Covers:
- compute_histogram parity with the client buildHistogram (utils/histogram.ts)
- compute_section_histograms scoping (aggregated vs per-object)
- HistogramSection model validation (numeric variables only, bin bounds)
- end-to-end rendering: histogram section -> inline SVG in the HTML report
"""

import sys
from pathlib import Path

import pytest

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from reports.generators.pdf_generator import PdfGenerator, _histogram_svg, _viridis_hex
from reports.models import HistogramSection, ReportGroup, ReportTemplate
from reports.statistics import (
    compute_histogram,
    compute_categorical_histogram,
    compute_section_histograms,
    extract_segment_shades,
    evaluation_run_label,
    evaluation_run_tags,
    evaluation_run_tag_string,
    MAX_RUN_TAG_FIELD_LEN,
)


# ── compute_histogram: parity with the client buildHistogram ─────


class TestComputeHistogram:
    def test_equal_width_bins_and_max_clamp(self):
        # Max value must land in the LAST bin (client: idx >= binCount -> binCount-1)
        bins = compute_histogram([0.0, 1.0, 5.0, 9.999, 10.0], 4)
        assert len(bins) == 4
        assert [b["low"] for b in bins] == [0.0, 2.5, 5.0, 7.5]
        assert [b["high"] for b in bins] == [2.5, 5.0, 7.5, 10.0]
        assert [b["count"] for b in bins] == [2, 0, 1, 2]

    def test_single_value_single_bin(self):
        assert compute_histogram([3.0, 3.0, 3.0], 10) == [
            {"low": 3.0, "high": 3.0, "count": 3}
        ]

    def test_empty(self):
        assert compute_histogram([], 10) == []

    def test_counts_conserved(self):
        values = [float(i % 7) for i in range(100)]
        bins = compute_histogram(values, 13)
        assert sum(b["count"] for b in bins) == len(values)

    def test_negative_range(self):
        bins = compute_histogram([-10.0, -5.0, 0.0], 3)
        assert bins[0]["low"] == -10.0
        assert bins[-1]["high"] == 0.0
        assert sum(b["count"] for b in bins) == 3


# ── compute_categorical_histogram: parity with the client ────────


class TestComputeCategoricalHistogram:
    def test_one_bin_per_label_numeric_sort(self):
        # Numeric-looking labels sort numerically (1 < 2 < 10), not lexically.
        bins = compute_categorical_histogram(["2", "1", "2", "10", "1"])
        assert bins == [
            {"label": "1", "count": 2},
            {"label": "2", "count": 2},
            {"label": "10", "count": 1},
        ]

    def test_non_numeric_labels_sort_alphabetically(self):
        bins = compute_categorical_histogram(["beta", "alpha", "beta"])
        assert bins == [
            {"label": "alpha", "count": 1},
            {"label": "beta", "count": 2},
        ]

    def test_empty(self):
        assert compute_categorical_histogram([]) == []

    def test_counts_conserved(self):
        labels = ["a", "b", "a", "c", "b", "a"]
        bins = compute_categorical_histogram(labels)
        assert sum(b["count"] for b in bins) == len(labels)


class TestExtractSegmentShades:
    def test_uses_classification_field(self):
        ev = {"segments": [
            {"classification": "1"},
            {"classification": "2"},
            {"classification": "1"},
        ]}
        assert extract_segment_shades(ev) == ["1", "2", "1"]

    def test_prefers_shade_name(self):
        ev = {"segments": [
            {"shade_name": "Shade A", "classification": "1"},
            {"classification": "2"},
        ]}
        assert extract_segment_shades(ev) == ["Shade A", "2"]

    def test_skips_empty(self):
        ev = {"segments": [
            {},
            {"classification": ""},
            {"classification": "3"},
        ]}
        assert extract_segment_shades(ev) == ["3"]


# ── compute_section_histograms scoping ───────────────────────────


def _group(object_ids_labs: dict[str, list[float]], label="Test Group") -> ReportGroup:
    evals = []
    for oid, labs in object_ids_labs.items():
        evals.append({
            "object_id": oid,
            "segments": [
                {"avg_lab": {"l": l, "a": 0, "b": 0}, "area": 10} for l in labs
            ],
        })
    return ReportGroup(
        id="g1", label=label, tags={},
        evaluation_ids=list(object_ids_labs.keys()),
        evaluations=evals, detections=[],
    )


class TestComputeSectionHistograms:
    def test_aggregated_pools_all_objects(self):
        group = _group({"obj_1": [50.0, 60.0], "obj_2": [70.0]})
        result = compute_section_histograms([group], "L*", "aggregated", 3)
        assert len(result) == 1
        assert result[0]["label"] == "Test Group"
        assert result[0]["objectId"] is None
        total = sum(b["count"] for b in result[0]["bins"])
        assert total == 3

    def test_per_object_one_entry_per_evaluation(self):
        group = _group({"obj_1": [50.0, 60.0], "obj_2": [70.0]})
        result = compute_section_histograms([group], "L*", "per-object", 3)
        assert [r["objectId"] for r in result] == ["obj_1", "obj_2"]
        assert sum(b["count"] for b in result[0]["bins"]) == 2
        assert sum(b["count"] for b in result[1]["bins"]) == 1

    def test_empty_evaluation_skipped(self):
        group = ReportGroup(
            id="g1", label="G", tags={},
            evaluation_ids=["obj_1", "obj_2"],
            evaluations=[
                {"object_id": "obj_1", "segments": []},
                {"object_id": "obj_2", "segments": [
                    {"avg_lab": {"l": 55.0, "a": 0, "b": 0}, "area": 10}
                ]},
            ],
            detections=[],
        )
        result = compute_section_histograms([group], "L*", "per-object", 5)
        assert [r["objectId"] for r in result] == ["obj_2"]

    def test_extracts_rgb_variables(self):
        group = ReportGroup(
            id="g1", label="G", tags={}, evaluation_ids=["obj_1"],
            evaluations=[{
                "object_id": "obj_1",
                "segments": [{"avg_rgb": {"r": 10, "g": 20, "b": 30}, "area": 10}],
            }],
            detections=[],
        )
        result = compute_section_histograms([group], "G", "aggregated", 5)
        assert sum(b["count"] for b in result[0]["bins"]) == 1

    def test_shade_categorical_aggregated(self):
        group = ReportGroup(
            id="g1", label="G", tags={}, evaluation_ids=["obj_1"],
            evaluations=[{
                "object_id": "obj_1",
                "segments": [
                    {"classification": "1", "area": 10},
                    {"classification": "2", "area": 10},
                    {"classification": "1", "area": 10},
                ],
            }],
            detections=[],
        )
        result = compute_section_histograms([group], "Shade", "aggregated", 30)
        assert len(result) == 1
        assert result[0]["categorical"] is True
        assert result[0]["bins"] == [
            {"label": "1", "count": 2},
            {"label": "2", "count": 1},
        ]

    def test_shade_categorical_per_object(self):
        group = ReportGroup(
            id="g1", label="G", tags={}, evaluation_ids=["obj_1", "obj_2"],
            evaluations=[
                {"object_id": "obj_1", "segments": [
                    {"classification": "1", "area": 10},
                    {"classification": "1", "area": 10},
                ]},
                {"object_id": "obj_2", "segments": [
                    {"classification": "2", "area": 10},
                ]},
            ],
            detections=[],
        )
        result = compute_section_histograms([group], "Shade", "per-object", 30)
        assert [r["objectId"] for r in result] == ["obj_1", "obj_2"]
        assert all(r["categorical"] for r in result)
        assert result[0]["bins"] == [{"label": "1", "count": 2}]
        assert result[1]["bins"] == [{"label": "2", "count": 1}]


# ── Per-collected-run histograms + run tags ──────────────────────


def _run_eval(object_id: str, run_id: str, run_label: str, tags, labs) -> dict:
    return {
        "object_id": object_id,
        "segments": [{"avg_lab": {"l": l, "a": 0, "b": 0}, "area": 10} for l in labs],
        "measurement": {"run_id": run_id, "run_label": run_label},
        "tags": tags,
    }


def _all_group(evals: list[dict]) -> list[ReportGroup]:
    return [ReportGroup(
        id="all", label="All Objects", tags={},
        evaluation_ids=[e["object_id"] for e in evals],
        evaluations=evals, detections=[],
    )]


class TestPerRunHistograms:
    def test_per_run_charts_when_multiple_runs(self):
        evals = [
            _run_eval("run0_obj_0", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [50.0, 60.0]),
            _run_eval("run0_obj_1", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [55.0]),
            _run_eval("run1_obj_0", "entry_b", "Run 2",
                      [{"key": "side", "value": "bottom"}], [70.0, 80.0]),
        ]
        result = compute_section_histograms(_all_group(evals), "L*", "aggregated", 3)
        # Run charts first, then the group aggregate as a summary
        assert [r["label"] for r in result] == [
            "Run 1 (side: top)", "Run 2 (side: bottom)", "All Objects",
        ]
        assert all(r["objectId"] is None for r in result)
        # Run 1 pools both of its objects (3 values); Run 2 has 2
        assert sum(b["count"] for b in result[0]["bins"]) == 3
        assert sum(b["count"] for b in result[1]["bins"]) == 2
        assert sum(b["count"] for b in result[2]["bins"]) == 5

    def test_per_run_charts_categorical_shade(self):
        evals = [
            {"object_id": "run0_obj_0",
             "segments": [{"classification": "A", "area": 10}, {"classification": "B", "area": 10}],
             "measurement": {"run_id": "entry_a", "run_label": "Run 1"},
             "tags": [{"key": "side", "value": "top"}]},
            {"object_id": "run1_obj_0",
             "segments": [{"classification": "B", "area": 10}, {"classification": "B", "area": 10}],
             "measurement": {"run_id": "entry_b", "run_label": "Run 2"},
             "tags": [{"key": "side", "value": "bottom"}]},
        ]
        result = compute_section_histograms(_all_group(evals), "Shade", "aggregated", 30)
        assert [r["label"] for r in result] == [
            "Run 1 (side: top)", "Run 2 (side: bottom)", "All Objects",
        ]
        assert result[0]["bins"] == [{"label": "A", "count": 1}, {"label": "B", "count": 1}]
        assert result[1]["bins"] == [{"label": "B", "count": 2}]
        assert result[2]["bins"] == [{"label": "A", "count": 1}, {"label": "B", "count": 3}]

    def test_single_run_keeps_single_chart(self):
        evals = [
            _run_eval("run0_obj_0", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [50.0]),
            _run_eval("run0_obj_1", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [60.0]),
        ]
        result = compute_section_histograms(_all_group(evals), "L*", "aggregated", 3)
        assert [r["label"] for r in result] == ["All Objects"]

    def test_tag_grouping_suppresses_run_charts(self):
        # Two tag groups: the group charts already provide the breakdown, so
        # per-run charts would duplicate them.
        g1 = ReportGroup(
            id="top", label="side: top", tags={"side": "top"},
            evaluation_ids=["run0_obj_0"],
            evaluations=[_run_eval("run0_obj_0", "entry_a", "Run 1",
                                   [{"key": "side", "value": "top"}], [50.0])],
            detections=[],
        )
        g2 = ReportGroup(
            id="bottom", label="side: bottom", tags={"side": "bottom"},
            evaluation_ids=["run1_obj_0"],
            evaluations=[_run_eval("run1_obj_0", "entry_b", "Run 2",
                                   [{"key": "side", "value": "bottom"}], [70.0])],
            detections=[],
        )
        result = compute_section_histograms([g1, g2], "L*", "aggregated", 3)
        assert [r["label"] for r in result] == ["side: top", "side: bottom"]

    def test_per_object_items_carry_tag_label(self):
        evals = [
            _run_eval("run0_obj_0", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [50.0]),
            _run_eval("run1_obj_0", "entry_b", "Run 2",
                      [{"key": "side", "value": "bottom"}], [70.0]),
        ]
        result = compute_section_histograms(_all_group(evals), "L*", "per-object", 3)
        assert result[0]["tagLabel"] == "side: top"
        assert result[1]["tagLabel"] == "side: bottom"

    def test_legacy_evals_without_runs_keep_group_chart(self):
        group = _group({"obj_1": [50.0], "obj_2": [70.0]})
        result = compute_section_histograms([group], "L*", "aggregated", 3)
        assert [r["label"] for r in result] == ["Test Group"]
        assert result[0].get("tagLabel") is None


class TestRunTagHelpers:
    def test_run_label_with_tags(self):
        ev = {"measurement": {"run_id": "e1", "run_label": "Run 1"},
              "tags": [{"key": "side", "value": "top"}, {"key": "tray", "value": "2"}]}
        assert evaluation_run_label(ev) == "Run 1 (side: top tray: 2)"
        assert evaluation_run_tag_string(ev) == "side: top tray: 2"

    def test_run_label_without_tags(self):
        ev = {"measurement": {"run_id": "e1", "run_label": "Run 1"}}
        assert evaluation_run_label(ev) == "Run 1"
        assert evaluation_run_tag_string(ev) == ""

    def test_tags_without_run_label(self):
        ev = {"tags": [{"key": "side", "value": "top"}]}
        assert evaluation_run_label(ev) == "side: top"

    def test_tags_defensively_validated(self):
        ev = {"measurement": {"run_label": "R"},
              "tags": [
                  {"key": "ok", "value": "v"},
                  {"key": 5, "value": "v"},        # key not a string
                  {"key": "k", "value": 7},        # value not a string
                  "not-a-dict",
                  {"key": "", "value": "v"},        # empty key
              ]}
        assert evaluation_run_tags(ev) == [("ok", "v")]

    def test_tags_not_a_list(self):
        assert evaluation_run_tags({"tags": "side: top"}) == []
        assert evaluation_run_tags({}) == []

    def test_tag_field_length_capped(self):
        ev = {"tags": [{"key": "k" * 200, "value": "v" * 200}]}
        k, v = evaluation_run_tags(ev)[0]
        assert len(k) == MAX_RUN_TAG_FIELD_LEN
        assert len(v) == MAX_RUN_TAG_FIELD_LEN


class TestRunTagsRendering:
    def _stats_template(self) -> ReportTemplate:
        return ReportTemplate(
            id="run_stats", name="Run Stats", description="",
            sections=[{
                "type": "statistics", "title": "Statistics", "visible": True,
                "variables": ["L*"], "scope": "per-object",
            }],
        )

    def _hist_template(self) -> ReportTemplate:
        return ReportTemplate(
            id="run_hist", name="Run Hist", description="",
            sections=[{
                "type": "histogram", "title": "Histogram", "visible": True,
                "variable": "L*", "scope": "aggregated", "binCount": 10,
            }],
        )

    def _two_runs(self) -> list[ReportGroup]:
        evals = [
            _run_eval("run0_obj_0", "entry_a", "Run 1",
                      [{"key": "side", "value": "top"}], [50.0, 60.0]),
            _run_eval("run1_obj_0", "entry_b", "Run 2",
                      [{"key": "side", "value": "bottom"}], [70.0, 80.0]),
        ]
        return _all_group(evals)

    def test_object_label_includes_run_tags(self):
        result = PdfGenerator().generate(template=self._stats_template(), groups=self._two_runs())
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        # Both objects are "ID 1" (first object of each run) — the run tags are
        # what makes them distinguishable.
        assert "Object: ID 1 (side: top)" in html
        assert "Object: ID 1 (side: bottom)" in html

    def test_object_label_escaped(self):
        evals = [_run_eval("run0_obj_0", "entry_a", "Run 1",
                           [{"key": "side", "value": "<img src=x>"}], [50.0])]
        result = PdfGenerator().generate(template=self._stats_template(), groups=_all_group(evals))
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "<img src=x>" not in html
        assert "&lt;img src=x&gt;" in html

    def test_per_run_histograms_render(self):
        result = PdfGenerator().generate(template=self._hist_template(), groups=self._two_runs())
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        # Two run charts + the "All Objects" aggregate
        assert html.count("<svg") == 3
        assert "Run 1 (side: top) (L*)" in html
        assert "Run 2 (side: bottom) (L*)" in html
        assert "All Objects (L*)" in html


# ── Model validation ─────────────────────────────────────────────


class TestHistogramSectionModel:
    def test_defaults(self):
        s = HistogramSection(type="histogram", title="H")
        assert s.visible is True
        assert s.variable == "L*"
        assert s.scope == "aggregated"
        assert s.binCount == 30

    def test_rejects_legacy_classification_variable(self):
        # "classification" is the stats-section name; the histogram uses "Shade".
        with pytest.raises(Exception):
            HistogramSection(type="histogram", title="H", variable="classification")

    def test_rejects_unknown_variable(self):
        with pytest.raises(Exception):
            HistogramSection(type="histogram", title="H", variable="Foo")

    def test_accepts_shade_variable(self):
        s = HistogramSection(type="histogram", title="H", variable="Shade")
        assert s.variable == "Shade"

    def test_bin_count_bounds(self):
        assert HistogramSection(type="histogram", title="H", binCount=5).binCount == 5
        assert HistogramSection(type="histogram", title="H", binCount=100).binCount == 100
        with pytest.raises(Exception):
            HistogramSection(type="histogram", title="H", binCount=4)
        with pytest.raises(Exception):
            HistogramSection(type="histogram", title="H", binCount=101)

    def test_scope_whitelist(self):
        with pytest.raises(Exception):
            HistogramSection(type="histogram", title="H", scope="group-level")


# ── End-to-end rendering ─────────────────────────────────────────


class TestHistogramRendering:
    def _template(self, scope="aggregated") -> ReportTemplate:
        return ReportTemplate(
            id="hist_test",
            name="Histogram Test",
            description="",
            sections=[
                {
                    "type": "histogram",
                    "title": "L* Distribution",
                    "visible": True,
                    "variable": "L*",
                    "scope": scope,
                    "binCount": 10,
                },
            ],
        )

    def _groups(self) -> list[ReportGroup]:
        return [ReportGroup(
            id="all", label="All Objects", tags={},
            evaluation_ids=["run0_obj_0", "run0_obj_1"],
            evaluations=[
                {"object_id": "run0_obj_0", "segments": [
                    {"avg_lab": {"l": 50.0, "a": 0, "b": 0}, "area": 100},
                    {"avg_lab": {"l": 55.0, "a": 0, "b": 0}, "area": 100},
                    {"avg_lab": {"l": 60.0, "a": 0, "b": 0}, "area": 100},
                ]},
                {"object_id": "run0_obj_1", "segments": [
                    {"avg_lab": {"l": 65.0, "a": 0, "b": 0}, "area": 100},
                ]},
            ],
            detections=[],
        )]

    def test_aggregated_renders_svg(self):
        result = PdfGenerator().generate(template=self._template(), groups=self._groups())
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "section-histogram" in html
        assert "L* Distribution" in html
        assert "<svg" in html
        # Axis labels: min 50.0 / max 65.0
        assert "50.0" in html and "65.0" in html
        # One chart for the single group
        assert html.count("<svg") == 1

    def test_per_object_renders_one_chart_per_object(self):
        result = PdfGenerator().generate(
            template=self._template(scope="per-object"), groups=self._groups()
        )
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        # Two objects -> two SVGs; object labels formatted like the stats section
        assert html.count("<svg") == 2
        assert "Object: ID 1 (L*)" in html
        assert "Object: ID 2 (L*)" in html

    def test_no_data_renders_placeholder(self):
        result = PdfGenerator().generate(template=self._template(), groups=[])
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "No evaluation data available for histogram" in html
        assert "<svg" not in html

    def _shade_template(self) -> ReportTemplate:
        return ReportTemplate(
            id="hist_shade", name="Shade Test", description="",
            sections=[{
                "type": "histogram", "title": "Shade Distribution", "visible": True,
                "variable": "Shade", "scope": "aggregated", "binCount": 30,
            }],
        )

    def _shade_groups(self) -> list[ReportGroup]:
        return [ReportGroup(
            id="all", label="All Objects", tags={},
            evaluation_ids=["run0_obj_0"],
            evaluations=[{
                "object_id": "run0_obj_0",
                "segments": [
                    {"classification": "A", "area": 100},
                    {"classification": "B", "area": 100},
                    {"classification": "A", "area": 100},
                ],
            }],
            detections=[],
        )]

    def test_shade_renders_categorical_labels(self):
        result = PdfGenerator().generate(
            template=self._shade_template(), groups=self._shade_groups()
        )
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "section-histogram" in html
        assert "Shade Distribution" in html
        assert "<svg" in html
        # One bar per shade -> category labels on the axis (no min/max numbers)
        assert ">A</text>" in html and ">B</text>" in html


class TestHistogramSvg:
    def test_viridis_endpoints_match_client(self):
        # frontend/src/utils/colormap.ts anchors [68,1,84] and [253,231,37]
        assert _viridis_hex(0.0) == "#440154"
        assert _viridis_hex(1.0) == "#fde725"

    def test_svg_geometry_matches_chart(self):
        svg = _histogram_svg([
            {"low": 0.0, "high": 1.0, "count": 0},
            {"low": 1.0, "high": 2.0, "count": 5},
        ])
        # viewBox height = topPad(18) + chartHeight(200) + bottomPad(18) = 236
        assert svg.startswith('<svg viewBox="0 0 1000 236"')
        assert 'stroke="rgba(255,255,255,0.3)"' in svg
        assert ">5</text>" in svg  # count label
        assert "0.0</text>" in svg and "2.0</text>" in svg  # min/max axis

    def test_svg_categorical(self):
        svg = _histogram_svg(
            [{"label": "A", "count": 2}, {"label": "B", "count": 1}],
            categorical=True,
        )
        assert svg.startswith('<svg viewBox="0 0 1000 236"')
        assert 'fill="#4f9cf9"' in svg  # single color, not viridis
        assert ">A</text>" in svg and ">B</text>" in svg  # category labels
        # No numeric min/max axis for categorical
        assert ">0.0</text>" not in svg and ">2.0</text>" not in svg

    def test_tallest_bar_label_not_clipped(self):
        # The count label above the tallest bar must sit below the top edge.
        svg = _histogram_svg([
            {"low": 0.0, "high": 1.0, "count": 1},
            {"low": 1.0, "high": 2.0, "count": 100},  # tallest
            {"low": 2.0, "high": 3.0, "count": 50},
        ])
        # The tallest bar's top is at topPad (18); its label is at 18 - 5 = 13 (> 0).
        assert 'y="13.00"' in svg

    def test_svg_empty(self):
        assert _histogram_svg([]) == ""
