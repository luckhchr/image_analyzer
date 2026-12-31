"""
Report Generation Module.
Generates comprehensive analysis reports with full traceability.
"""

from .models import (
    DerivedExpression,
    GroupStatistics,
    ObjectStatistics,
    ReportGenerationRequest,
    ReportGenerationResult,
    ReportGroup,
    ReportSection,
    ReportTag,
    ReportTemplate,
    StatResult,
    TestdataValues,
)
from .template_manager import TemplateManager, get_template_manager
from .statistics import compute_all_statistics, compute_object_statistics, compute_group_statistics

__all__ = [
    "DerivedExpression",
    "GroupStatistics",
    "ObjectStatistics",
    "ReportGenerationRequest",
    "ReportGenerationResult",
    "ReportGroup",
    "ReportSection",
    "ReportTag",
    "ReportTemplate",
    "StatResult",
    "TestdataValues",
    "TemplateManager",
    "get_template_manager",
    "compute_all_statistics",
    "compute_object_statistics",
    "compute_group_statistics",
]
