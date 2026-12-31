"""
Smoke tests for report generation pipeline.
Catches common errors before they hit production.
"""

import pytest
from reports.generators.pdf_generator import PdfGenerator
from reports.template_manager import get_template_manager
from reports.statistics import (
    compute_stat_result,
    evaluate_derived_expression,
    compute_object_statistics,
)


class TestReportGeneration:
    """End-to-end smoke tests for report generation."""

    def test_generate_empty_report(self):
        """Generate a PDF with no data — should not crash."""
        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None, "Default template must exist"

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[])

        assert result["report_id"].startswith("rpt_")
        # pdf_path is an alias for html_path (PDF produced by browser print-to-PDF)
        assert result["html_path"].endswith(".html")

        from pathlib import Path
        html_path = Path(result["html_path"])
        assert html_path.exists(), f"HTML not created: {html_path}"
        assert html_path.stat().st_size > 0, "HTML is empty"

    def test_generate_with_evaluations(self):
        """Generate a PDF with sample evaluation data."""
        from reports.models import ReportGroup

        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        # Minimal evaluation data
        eval_data = {
            "object_id": "test_obj_1",
            "segments": [
                {"avg_lab": {"l": 50, "a": 10, "b": 20}, "area": 100},
                {"avg_lab": {"l": 60, "a": 15, "b": 25}, "area": 120},
            ],
        }

        group = ReportGroup(
            id="test_group",
            label="Test Group",
            tags={"side": "top"},
            evaluation_ids=["test_obj_1"],
            evaluations=[eval_data],
            detections=[],
        )

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[group])

        from pathlib import Path
        pdf_path = Path(result["pdf_path"])
        assert pdf_path.exists(), f"PDF not created: {pdf_path}"
        assert pdf_path.stat().st_size > 0, "PDF is empty"


class TestStatisticsEngine:
    """Tests for the statistics computation engine."""

    def test_basic_stats(self):
        """Compute basic stats on a known dataset."""
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        result = compute_stat_result("L*", values)

        assert result.count == 5
        assert abs(result.mean - 30.0) < 0.01
        assert abs(result.median - 30.0) < 0.01
        assert abs(result.min - 10.0) < 0.01
        assert abs(result.max - 50.0) < 0.01

    def test_derived_expression_max_minus_mean(self):
        """Test derived expression: max - mean."""
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        stat = compute_stat_result("L*", values)
        result = evaluate_derived_expression("max - mean", stat)

        assert abs(result - 20.0) < 0.01  # 50 - 30 = 20

    def test_derived_expression_p95_minus_p5(self):
        """Test derived expression: p95 - p5."""
        import numpy as np
        values = list(np.random.normal(50, 10, 100))
        stat = compute_stat_result("L*", values)
        result = evaluate_derived_expression("p95 - p5", stat)

        assert result > 0, "Spread should be positive"

    def test_object_stats_with_dict_expressions(self):
        """Test object statistics with dict-based derived expressions (from JSON templates)."""
        eval_data = {
            "object_id": "test_obj",
            "segments": [
                {"avg_lab": {"l": 50, "a": 10, "b": 20}, "area": 100},
                {"avg_lab": {"l": 60, "a": 15, "b": 25}, "area": 120},
            ],
        }

        # Dict expressions as they come from JSON templates
        exprs = [
            {"id": "e1", "label": "Deviation", "expression": "max - mean"},
        ]

        result = compute_object_statistics(eval_data, ["L*"], derived_expressions=exprs)
        assert len(result.stats) == 1
        assert result.derived is not None
        assert len(result.derived) > 0


class TestTemplateManager:
    """Tests for template loading and CRUD."""

    def test_default_template_exists(self):
        """Default template should load successfully."""
        manager = get_template_manager()
        templates = manager.list_templates()
        assert "default" in templates, "Default template must exist"

    def test_default_template_has_sections(self):
        """Default template should have all expected sections."""
        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None
        section_types = [s.type for s in template.sections]
        assert "testdata" in section_types
        assert "images" in section_types
        assert "statistics" in section_types

    def test_generate_with_image(self):
        """Generate a PDF with an embedded image."""
        import base64
        from io import BytesIO
        from PIL import Image as PILImage
        from reports.models import ReportGroup

        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        # Create a small test image using Pillow
        img = PILImage.new("RGB", (10, 10), color="red")
        buf = BytesIO()
        img.save(buf, format="PNG")
        png_data = base64.b64encode(buf.getvalue()).decode()
        data_uri = f"data:image/png;base64,{png_data}"

        eval_data = {
            "object_id": "test_obj_1",
            "segments": [
                {"avg_lab": {"l": 50, "a": 10, "b": 20}, "area": 100},
            ],
        }

        group = ReportGroup(
            id="test_group",
            label="Test Group",
            tags={"side": "top"},
            evaluation_ids=["test_obj_1"],
            evaluations=[eval_data],
            detections=[],
        )

        generator = PdfGenerator()
        result = generator.generate(
            template=template,
            groups=[group],
            image_data_uris={"original_thumbnail": data_uri},
        )

        from pathlib import Path
        pdf_path = Path(result["pdf_path"])
        assert pdf_path.exists(), f"PDF not created: {pdf_path}"
        assert pdf_path.stat().st_size > 0, "PDF is empty"

    def test_generate_with_image_meta_traceability(self):
        """image_meta (uuid, name, hash) must be rendered in the report HTML."""
        from reports.models import ReportGroup, ImageMeta

        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        eval_data = {
            "object_id": "test_obj_1",
            "segments": [{"avg_lab": {"l": 50, "a": 10, "b": 20}, "area": 100}],
        }
        group = ReportGroup(
            id="test_group",
            label="Test Group",
            tags={},
            evaluation_ids=["test_obj_1"],
            evaluations=[eval_data],
            detections=[],
        )

        image_meta = [
            ImageMeta(
                label="Run 1",
                name="sample_photo.jpg",
                uuid="abc123def456",
                hash="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            )
        ]

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[group], image_meta=image_meta)

        from pathlib import Path
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "Image Traceability" in html, "Traceability section missing"
        assert "sample_photo.jpg" in html, "Image name missing"
        assert "abc123def456" in html, "UUID missing"
        assert "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" in html, "Hash missing"

    def test_generate_image_meta_lut_column(self):
        """The traceability table has a per-run LUT column; runs without a LUT
        show a placeholder so multiple distinct LUTs stay visible."""
        from reports.models import ImageMeta

        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        image_meta = [
            ImageMeta(label="Run 1", name="a.png", uuid="u1", hash="h1",
                      lutId="lut_a", lutName="LUT Alpha"),
            ImageMeta(label="Run 2", name="b.png", uuid="u2", hash="h2",
                      lutId="lut_b", lutName="LUT Beta"),
            ImageMeta(label="Run 3", name="c.png", uuid="u3", hash="h3"),
        ]

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[], image_meta=image_meta)

        from pathlib import Path
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "<th>LUT</th>" in html, "LUT column header missing"
        assert "LUT Alpha" in html, "First run's LUT name missing"
        assert "LUT Beta" in html, "Second run's LUT name missing"

    def test_generate_image_meta_label_with_tags_escaped(self):
        """The traceability Run label carries the collector tags (e.g. 'Run 1
        (side: top)') and any HTML special characters in it must be escaped."""
        from reports.models import ImageMeta

        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        image_meta = [
            ImageMeta(label="Run 1 (side: top)", name="a.jpg", uuid="u1", hash="h1"),
            ImageMeta(label="Run 2 (side: bottom <script>)", name="b.jpg", uuid="u2", hash="h2"),
        ]

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[], image_meta=image_meta)

        from pathlib import Path
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "Run 1 (side: top)" in html, "Tag-augmented run label missing"
        assert "Run 2 (side: bottom &lt;script&gt;)" in html, "Label not escaped"
        assert "<script>" not in html, "Raw HTML injected via run label"

    def test_generate_without_image_meta_omits_traceability(self):
        """No image_meta → no traceability section rendered."""
        manager = get_template_manager()
        template = manager.load_template("default")
        assert template is not None

        generator = PdfGenerator()
        result = generator.generate(template=template, groups=[])

        from pathlib import Path
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "Image Traceability" not in html, "Traceability section should be absent"
