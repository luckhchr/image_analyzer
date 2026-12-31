"""
Base classes and interfaces for image acquisition sources.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class ImageSourceInfo:
    """Information about an image source."""
    id: str
    name: str
    type: str  # 'file', 'usb_camera', 'network_camera', 'ccapi'
    available: bool
    capabilities: dict


class BaseImageSource(ABC):
    """Abstract base class for all image sources."""

    @property
    @abstractmethod
    def source_id(self) -> str:
        """Unique identifier for this source."""
        pass

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable name for this source."""
        pass

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Type of the source (file, usb_camera, etc.)"""
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Check if source is available."""
        pass

    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize the source. Returns True on success."""
        pass

    @abstractmethod
    async def capture(self) -> Optional[np.ndarray]:
        """Capture a single image. Returns numpy array (BGR format)."""
        pass

    @abstractmethod
    async def start_stream(self, callback=None):
        """Start continuous streaming."""
        pass

    @abstractmethod
    async def stop_stream(self):
        """Stop continuous streaming."""
        pass

    @abstractmethod
    async def close(self):
        """Close the source and release resources."""
        pass

    @property
    def capabilities(self) -> dict:
        """Return source capabilities (resolution, fps, etc.)"""
        return {}


class SourceManager:
    """Manages multiple image sources."""

    def __init__(self):
        self._sources: dict[str, BaseImageSource] = {}
        self._active_source: Optional[BaseImageSource] = None

    def register_source(self, source: BaseImageSource):
        """Register a new image source."""
        self._sources[source.source_id] = source

    def get_source(self, source_id: str) -> Optional[BaseImageSource]:
        """Get a source by ID."""
        return self._sources.get(source_id)

    def list_sources(self) -> list[ImageSourceInfo]:
        """List all registered sources."""
        info_list = []
        for source in self._sources.values():
            info_list.append(ImageSourceInfo(
                id=source.source_id,
                name=source.source_name,
                type=source.source_type,
                available=source.is_available,
                capabilities=source.capabilities
            ))
        return info_list

    async def set_active_source(self, source_id: str) -> bool:
        """Set the active image source."""
        source = self.get_source(source_id)
        if source and source.is_available:
            if self._active_source:
                await self._active_source.close()
            self._active_source = source
            return True
        return False

    async def capture(self) -> Optional[np.ndarray]:
        """Capture from active source."""
        if self._active_source:
            return await self._active_source.capture()
        return None
