"""
Source Manager - Manages multiple image sources
"""

from typing import Optional, Dict
import numpy as np

from acquire.base import BaseImageSource, ImageSourceInfo


class SourceManager:
    """Manages multiple image sources."""

    def __init__(self):
        self._sources: Dict[str, BaseImageSource] = {}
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

    async def close(self):
        """Close all sources."""
        for source in self._sources.values():
            await source.close()
        self._active_source = None
