"""
Layout contract tests — validate generated HTML report matches preview panel structure.

These tests catch drift between the template builder preview and the generated HTML output.
Run: pytest tests/test_report_layout.py -v
"""

import base64
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image as PILImage

# Ensure backend is on path
backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(backend_dir))

from reports.generators.pdf_generator import PdfGenerator, _format_caption
from reports.models import (
    ReportTemplate, TestdataValues, ReportGroup, ObjectStatistics, GroupStatistics,
    TestdataSection, ImagesSection, ThumbnailSection, StatisticsSection,
)


def create_svg_data_uri(width: int, height: int, label: str = "test") -> str:
    """Create a small SVG data URI for testing."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">' \
          f'<rect width="100%" height="100%" fill="#4a6278"/>' \
          f'</svg>'
    b64 = base64.b64encode(svg.encode()).decode()
    return f"data:image/svg+xml;base64,{b64}"


def create_png_data_uri(width: int, height: int) -> str:
    """Create a small PNG data URI for testing."""
    img = PILImage.new("RGB", (width, height), color=(74, 98, 120))
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


@pytest.fixture
def generator():
    """Create a fresh PdfGenerator for each test."""
    return PdfGenerator()


@pytest.fixture
def mock_image_uris():
    """Mock image URIs matching the variant naming convention."""
    return {
        "run_1_original": create_png_data_uri(800, 600),
        "run_1_evaluated_labeled": create_png_data_uri(800, 600),
        "run_2_original": create_png_data_uri(800, 600),
    }


@pytest.fixture
def mock_testdata():
    """Mock test data."""
    return TestdataValues(
        date_="2024-01-15",
        operator="Test User",
        device="Camera X-51mm",
        testType="Color Inspection",
        lutInfo={"name": "test_profile"},
        lutAgeDays=12.3,
    )


@pytest.fixture
def mock_groups():
    """Mock report groups with evaluations."""
    return [
        ReportGroup(
            id="default",
            label="Default Group",
            evaluations=[],
        ),
    ]


# ── Section Order Tests ────────────────────────────────────────────

class TestSectionOrdering:
    """Verify sections render in template-defined order, matching preview."""

    def test_sections_render_in_template_order(self, generator, mock_image_uris, mock_testdata):
        """Sections must appear in HTML in the same order as template.sections."""
        # Create template with specific section order: images → thumbnails → statistics
        sections = [
            ImagesSection(title="Full Images", variants=[], maxWidth=1500),
            ThumbnailSection(title="Thumbs", variants=[], thumbnailSize=250),
            TestdataSection(title="Test Info", fields=["date", "operator"]),
        ]

        template = ReportTemplate(
            id="test_order",
            name="Order Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], testdata=mock_testdata, image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        # Find positions of section titles in HTML
        images_pos = html.find("Full Images")
        thumbs_pos = html.find("Thumbs")
        testdata_pos = html.find("Test Info")

        assert images_pos > 0, "Images section not found"
        assert thumbs_pos > 0, "Thumbnails section not found"
        assert testdata_pos > 0, "Testdata section not found"

        # Verify order matches template.sections: images → thumbnails → testdata
        assert images_pos < thumbs_pos < testdata_pos, \
            f"Section order mismatch: images@{images_pos}, thumbs@{thumbs_pos}, testdata@{testdata_pos}"

    def test_hidden_sections_not_rendered(self, generator, mock_image_uris, mock_testdata):
        """Hidden sections must not appear in HTML output."""
        sections = [
            ImagesSection(title="Visible Images", variants=[], maxWidth=1500),
            ThumbnailSection(title="Hidden Thumbs", visible=False, variants=[], thumbnailSize=250),
        ]

        template = ReportTemplate(
            id="test_hidden",
            name="Hidden Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], testdata=mock_testdata, image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "Visible Images" in html
        assert "Hidden Thumbs" not in html


# ── Image Size Tests ───────────────────────────────────────────────

class TestImageSizing:
    """Verify image widths match template settings (percentage of A4 page)."""

    def test_thumbnail_width_matches_setting(self, generator, mock_image_uris):
        """Thumbnail images must use percentage width derived from thumbnailSize / PAGE_WIDTH_PX."""
        thumb_size = 250
        page_width_px = 2480
        expected_pct = round(thumb_size / page_width_px * 100, 1)
        sections = [
            ThumbnailSection(title="Thumbnails", variants=[], thumbnailSize=thumb_size),
        ]

        template = ReportTemplate(
            id="test_thumb_size",
            name="Thumb Size Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        # Check that percentage width is applied (thumb_size / 2480 * 100%)
        assert f"{expected_pct}%" in html, \
            f"Thumbnail width should be {expected_pct}% but not found in HTML"

    def test_image_width_matches_setting(self, generator, mock_image_uris):
        """Full images must use percentage width derived from maxWidth / PAGE_WIDTH_PX."""
        max_w = 1200
        page_width_px = 2480
        expected_pct = round(max_w / page_width_px * 100, 1)
        sections = [
            ImagesSection(title="Images", variants=[], maxWidth=max_w),
        ]

        template = ReportTemplate(
            id="test_img_size",
            name="Image Size Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert f"{expected_pct}%" in html, \
            f"Image width should be {expected_pct}% but not found in HTML"


# ── A4 Page Layout Tests ───────────────────────────────────────────

class TestA4PageLayout:
    """Verify the generated HTML has proper A4 print layout."""

    def test_has_a4_page_css(self, generator, mock_image_uris):
        """HTML must contain @page { size: A4 } for correct print sizing."""
        sections = [
            TestdataSection(title="Test Info", fields=["date"]),
        ]

        template = ReportTemplate(
            id="test_a4",
            name="A4 Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "@page" in html, "Missing @page CSS rule for print layout"
        assert "size: A4" in html or "size:a4" in html.replace(" ", ""), \
            "A4 page size not specified in @page rule"

    def test_has_print_media_query(self, generator, mock_image_uris):
        """HTML must have @media print styles for proper print rendering."""
        sections = [
            TestdataSection(title="Test Info", fields=["date"]),
        ]

        template = ReportTemplate(
            id="test_print",
            name="Print Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "@media print" in html, "Missing @media print CSS for print-to-PDF workflow"

    def test_has_print_button(self, generator, mock_image_uris):
        """HTML must have a print button for the print-to-PDF workflow."""
        sections = [
            TestdataSection(title="Test Info", fields=["date"]),
        ]

        template = ReportTemplate(
            id="test_btn",
            name="Button Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "window.print()" in html, \
            "Missing print button with window.print() for print-to-PDF workflow"

    def test_section_title_has_break_after_avoid(self, generator, mock_image_uris):
        """Section titles must have break-after: avoid so they don't stand alone on a page."""
        sections = [
            TestdataSection(title="Test Info", fields=["date"]),
        ]

        template = ReportTemplate(
            id="test_break_after",
            name="Break After Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "break-after: avoid" in html or "page-break-after: avoid" in html, \
            "Section titles must have break-after/page-break-after: avoid to prevent orphaning"

    def test_content_has_break_before_avoid(self, generator, mock_image_uris):
        """Content elements must have break-before: avoid so heading and content stay together."""
        sections = [
            ImagesSection(title="Images", variants=[], maxWidth=1000),
        ]

        template = ReportTemplate(
            id="test_break_before",
            name="Break Before Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "break-before: avoid" in html or "page-break-before: avoid" in html, \
            "Content elements must have break-before/page-break-before: avoid to keep heading with content"


# ── Table Structure Tests ──────────────────────────────────────────

class TestTableStructure:
    """Verify table headers and structure match preview panel."""

    def test_stats_table_has_correct_headers(self, generator):
        """Statistics tables must have the same column headers as preview."""
        # PreviewPanel uses: Variable | Count | Mean | Min | Max | Std Dev (6 columns)
        expected_headers = ["Variable", "Count", "Mean", "Min", "Max", "Std Dev"]

        sections = [
            StatisticsSection(title="Statistics", variables=["L*"], scope="both"),
        ]

        template = ReportTemplate(
            id="test_stats",
            name="Stats Test",
            description="",
            sections=sections,
        )

        # Create mock groups with stats data
        groups = [
            ReportGroup(
                id="default",
                label="Default Group",
                evaluations=[{
                    "object_id": "obj_0",
                    "segments": [{"avg_lab": {"l": 50, "a": 10, "b": 20}, "area": 100}],
                }],
            ),
        ]

        result = generator.generate(template, groups)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        for header in expected_headers:
            assert f"<th>{header}</th>" in html or f'<th class="num">{header}</th>' in html, \
                f"Missing stats table header: {header}"

    def test_stats_section_title_always_rendered(self, generator):
        """Statistics section title must appear even when there is no data (matches PreviewPanel)."""
        sections = [
            StatisticsSection(title="My Stats", variables=["L*"], scope="both"),
        ]

        template = ReportTemplate(
            id="test_stats_title",
            name="Stats Title Test",
            description="",
            sections=sections,
        )

        # Empty groups — no evaluation data at all
        result = generator.generate(template, [])
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert 'class="section-title">My Stats</h2>' in html or '>My Stats<' in html, \
            "Statistics section title must be rendered even with no data"


# ── Caption Formatting Tests ───────────────────────────────────────

class TestCaptionFormatting:
    """Verify image captions match preview panel formatting."""

    def test_caption_formats_object_id(self):
        """Captions should convert obj_N to ID N+1 (1-based)."""
        assert "ID 1" in _format_caption("run_1_obj_0_original")

    def test_caption_formats_variant(self):
        """Captions should format variant names properly."""
        result = _format_caption("run_1_original")
        assert "Original" in result

    def test_caption_formats_evaluated_labeled(self):
        """Captions should format 'evaluated labeled' as 'Evaluated (Labeled)'."""
        result = _format_caption("run_1_obj_0_evaluated_labeled")
        assert "Evaluated (Labeled)" in result

    def test_caption_in_html_output(self, generator, mock_image_uris):
        """Captions in HTML output should match _format_caption function."""
        sections = [
            ThumbnailSection(title="Thumbnails", variants=[], thumbnailSize=250),
        ]

        template = ReportTemplate(
            id="test_caption",
            name="Caption Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        # Verify captions appear in HTML (at least one should be present)
        assert "Original" in html or "Evaluated" in html, \
            "No formatted captions found in HTML output"


# ── Variant Filtering Tests ────────────────────────────────────────

class TestVariantFiltering:
    """Verify variant filtering works correctly for images."""

    def test_only_selected_variants_rendered(self, generator):
        """Only images matching selected variants should appear in output."""
        uris = {
            "run_1_original": create_png_data_uri(400, 300),
            "run_1_evaluated_labeled": create_png_data_uri(400, 300),
        }

        sections = [
            ThumbnailSection(title="Thumbs", variants=["original"], thumbnailSize=250),
        ]

        template = ReportTemplate(
            id="test_variants",
            name="Variant Test",
            description="",
            sections=sections,
        )

        result = generator.generate(template, [], image_data_uris=uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        assert "Original" in html or "original" in html.lower(), \
            "Selected variant 'original' not found in output"
        # evaluated_labeled should NOT appear since only 'original' was selected
        assert "evaluated_labeled" not in html, \
            "Non-selected variant 'evaluated_labeled' should not appear"


# ── Integration: Full Report Structure ─────────────────────────────

class TestFullReportStructure:
    """End-to-end test with all section types."""

    def test_full_report_has_all_sections(self, generator, mock_image_uris, mock_testdata):
        """A report with all section types should render each correctly."""
        thumb_size = 250
        max_w = 1500
        page_width_px = 2480
        expected_thumb_pct = round(thumb_size / page_width_px * 100, 1)
        expected_img_pct = round(max_w / page_width_px * 100, 1)

        sections = [
            TestdataSection(title="Test Information", fields=["date", "operator", "device"]),
            ThumbnailSection(title="Thumbnails", variants=[], thumbnailSize=thumb_size),
            ImagesSection(title="Full Resolution Images", variants=["original"], maxWidth=max_w),
        ]

        template = ReportTemplate(
            id="test_full",
            name="Full Report Test",
            description="Test report with all sections",
            sections=sections,
        )

        result = generator.generate(template, [], testdata=mock_testdata, image_data_uris=mock_image_uris)
        html_path = Path(result["html_path"])
        html = html_path.read_text()

        # Verify all section titles present in correct order
        assert "Test Information" in html
        assert "Thumbnails" in html
        assert "Full Resolution Images" in html

        # Verify testdata fields rendered
        assert "2024-01-15" in html  # date_ value
        assert "Test User" in html    # operator value

        # Verify images present with correct percentage sizing (matches PreviewPanel)
        assert f'{expected_thumb_pct}%' in html, f"Thumbnail width {expected_thumb_pct}% not found"
        assert f'{expected_img_pct}%' in html, f"Image width {expected_img_pct}% not found"

        # Verify A4 layout (template uses "@page { size: A4 portrait; ... }")
        assert "@page" in html
        assert "A4" in html, "A4 page size not referenced in output"

        # Verify A4 page container (matches PreviewPanel white box on gray background)
        assert 'class="a4-page"' in html, "Missing A4 page container"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
