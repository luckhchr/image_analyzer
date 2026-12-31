"""
Report data models.
Pydantic equivalents for the report system types.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, Literal, Optional, Union, Annotated

from pydantic import BaseModel, Field


# ── Tags & Grouping ───────────────────────────────────────────────


class ReportTag(BaseModel):
    key: str
    value: str


class ReportGroup(BaseModel):
    id: str
    label: str
    tags: dict[str, str] = Field(default_factory=dict)
    evaluation_ids: list[str] = Field(default_factory=list, alias="evaluationIds")
    evaluations: list[dict[str, Any]] = Field(default_factory=list)
    detections: list[dict[str, Any]] = Field(default_factory=list)


# ── Statistics ────────────────────────────────────────────────────

StatVariable = Literal["L*", "a*", "b*", "C", "h°", "L", "S", "H", "area", "classification"]
StatScope = Literal["per-object", "group-level", "both"]
# Numeric variables plus the categorical Shade (one bar per shade).
HistogramVariable = Literal["L*", "a*", "b*", "C", "h°", "L", "S", "H", "area", "R", "G", "B", "Shade"]
HistogramScope = Literal["aggregated", "per-object"]


class DerivedExpression(BaseModel):
    id: str = Field(max_length=100)
    label: str = Field(max_length=200)
    expression: str = Field(max_length=200)


class StatResult(BaseModel):
    variable: str
    count: int
    mean: float = 0.0
    median: float = 0.0
    min: float = 0.0
    max: float = 0.0
    stdDev: float = 0.0
    range: float = 0.0
    percentiles: dict[str, float] = Field(default_factory=dict)
    mostFrequent: Optional[str] = None


class DerivedStatResult(BaseModel):
    expressionId: str
    label: str
    expression: str
    value: float


class ObjectStatistics(BaseModel):
    objectId: str
    stats: list[StatResult]
    derived: Optional[list[DerivedStatResult]] = None


class GroupStatistics(BaseModel):
    groupId: str
    groupLabel: str
    stats: list[StatResult]
    derived: Optional[list[DerivedStatResult]] = None


# ── Report Sections ───────────────────────────────────────────────

TestdataField = Literal["date", "operator", "device", "test_type", "names", "lut_info", "lut_age_days"]
ImageVariant = Literal["original", "evaluated_labeled", "evaluated_unlabeled"]


class TestdataSection(BaseModel):
    type: Literal["testdata"] = "testdata"
    title: str
    visible: bool = True
    fields: list[TestdataField]


class ImagesSection(BaseModel):
    type: Literal["images"] = "images"
    title: str
    visible: bool = True
    variants: list[ImageVariant]
    maxWidth: Optional[int] = None
    overlayFontSize: Optional[int] = None


class ThumbnailSection(BaseModel):
    type: Literal["thumbnails"] = "thumbnails"
    title: str
    visible: bool = True
    variants: list[ImageVariant]
    thumbnailSize: Optional[int] = None


class StatisticsSection(BaseModel):
    type: Literal["statistics"] = "statistics"
    title: str
    visible: bool = True
    variables: list[StatVariable]
    derivedExpressions: Optional[list[DerivedExpression]] = None
    scope: StatScope = "both"
    percentiles: Optional[list[str]] = None


class ComparisonSection(BaseModel):
    type: Literal["comparison"] = "comparison"
    title: str
    visible: bool = True
    groupingKeys: list[str]
    variables: list[StatVariable]
    chartType: Optional[Literal["bar", "boxplot", "table"]] = None


class HistogramSection(BaseModel):
    """Distribution chart of a numeric variable over the verified segment values."""
    type: Literal["histogram"] = "histogram"
    title: str
    visible: bool = True
    variable: HistogramVariable = "L*"
    scope: HistogramScope = "aggregated"
    binCount: int = Field(default=30, ge=5, le=100)


class PluginSection(BaseModel):
    type: Literal["plugin"] = "plugin"
    title: str
    visible: bool = True
    pluginId: str
    config: Optional[dict[str, Any]] = None


ReportSection = Annotated[Union[TestdataSection, ImagesSection, ThumbnailSection, StatisticsSection, ComparisonSection, HistogramSection, PluginSection], Field(discriminator='type')]


# ── Template ──────────────────────────────────────────────────────


class ReportTemplate(BaseModel):
    id: str = Field(max_length=100)
    name: str = Field(max_length=200)
    description: Optional[str] = Field(None, max_length=500)
    sections: list[ReportSection] = Field(default_factory=list)
    pluginRef: Optional[str] = Field(None, max_length=100)


# ── Generation Request / Result ───────────────────────────────────


class TestdataValues(BaseModel):
    model_config = {"populate_by_name": True}

    date_: Optional[str] = Field(None, alias="date")
    operator: Optional[str] = None
    device: Optional[str] = None
    testType: Optional[str] = None
    names: Optional[list[str]] = None
    lutInfo: Optional[dict[str, Any]] = None
    lutAgeDays: Optional[float] = None


class ImageMeta(BaseModel):
    """Per-run source image traceability info (name, storage UUID, content hash).

    ``uuid``/``hash`` identify the file actually measured — when a LUT is
    applied to the image this is the corrected (``__lut_``) working copy.
    ``lutId`` is the LUT used for the run; ``lutName`` is resolved server-side.
    """
    label: Optional[str] = None
    name: Optional[str] = None
    uuid: Optional[str] = None
    hash: Optional[str] = None
    lutId: Optional[str] = None
    lutName: Optional[str] = None


class ReportGenerationRequest(BaseModel):
    templateId: str
    sessionId: str
    groupingKeys: Optional[list[str]] = None
    testdata: Optional[TestdataValues] = None
    evaluations: list[dict[str, Any]] = Field(default_factory=list)
    detections: list[dict[str, Any]] = Field(default_factory=list)
    tags: Optional[list[ReportTag]] = None
    image_data_uris: Optional[Dict[str, str]] = None
    image_meta: Optional[list[ImageMeta]] = None
    # Per-run detection geometry for server-side image rendering (visual chrome:
    # contour outlines, area labels). Keyed by run_id. Strictly validated.
    run_detections: Optional[Dict[str, list[dict[str, Any]]]] = None
    # Reference a saved session instead of sending evaluations inline
    useSessionId: bool = False
    # Full detection/evaluation settings snapshot (detection/evaluation/overlay/
    # pixel blocks). Kept as free-form dicts: the frontend safety-net tests
    # assert completeness, the server uses the value-affecting parts (e.g. the
    # min-segment threshold travels per-evaluation in the measurement block).
    settings: Optional[Dict[str, Any]] = None


class ReportGenerationResult(BaseModel):
    reportId: str
    format: Literal["pdf", "html"]
    generatedAt: str
    downloadUrl: str
    previewUrl: Optional[str] = None
