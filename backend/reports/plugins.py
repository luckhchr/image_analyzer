"""
Plugin registry for custom report sections.
Advanced users can write Python plugins to render custom report content.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class ReportSectionPlugin(ABC):
    """Base class for custom report section plugins."""

    @property
    @abstractmethod
    def plugin_id(self) -> str:
        """Unique identifier for this plugin."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        ...

    @abstractmethod
    def render_section(self, data: Dict[str, Any]) -> str:
        """Render HTML fragment for the report section.

        Args:
            data: Context data including evaluations, groups, statistics.

        Returns:
            HTML string to embed in the report.
        """
        ...

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate plugin configuration. Returns list of error messages."""
        return []


_plugin_registry: Dict[str, ReportSectionPlugin] = {}


def register_plugin(plugin: ReportSectionPlugin) -> None:
    """Register a report section plugin."""
    _plugin_registry[plugin.plugin_id] = plugin


def get_plugin(plugin_id: str) -> ReportSectionPlugin | None:
    """Get a registered plugin by ID."""
    return _plugin_registry.get(plugin_id)


def list_plugins() -> List[str]:
    """List all registered plugin IDs."""
    return list(_plugin_registry.keys())
