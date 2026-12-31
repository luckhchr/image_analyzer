# Image Acquisition Module
"""
Handles all image input sources with a unified interface.
Supports file upload, USB cameras (UVC), network cameras (MJPEG), and Canon CCAPI.
"""

from acquire.base import BaseImageSource, SourceManager, ImageSourceInfo
from acquire.source_manager import SourceManager as SourceManagerImpl

__all__ = ['BaseImageSource', 'SourceManager', 'ImageSourceInfo']
