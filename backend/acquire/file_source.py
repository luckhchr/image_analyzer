"""
File Source - Image acquisition from file uploads
"""

import os
from typing import Optional, Callable
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import cv2
from PIL import Image
import io

from acquire.base import BaseImageSource, ImageSourceInfo


@dataclass
class UploadedImage:
    """Represents an uploaded image."""
    filename: str
    filepath: str
    width: int
    height: int
    channels: int
    format: str
    uuid: str = ""
    sha256: str = ""

    @property
    def shape(self) -> tuple:
        return (self.height, self.width, self.channels)


class FileSource(BaseImageSource):
    """Image source for file uploads."""

    def __init__(self, upload_dir: str = "./data/uploads"):
        self._upload_dir = Path(upload_dir)
        self._current_image: Optional[UploadedImage] = None
        self._image_data: Optional[np.ndarray] = None

        # Create upload directory if it doesn't exist
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    @property
    def source_id(self) -> str:
        """Unique identifier for this source."""
        return "file_upload"

    @property
    def source_name(self) -> str:
        """Human-readable name for this source."""
        return "File Upload"

    @property
    def source_type(self) -> str:
        """Type of the source."""
        return "file"

    @property
    def is_available(self) -> bool:
        """File source is always available."""
        return True

    @property
    def capabilities(self) -> dict:
        """Return file source capabilities."""
        return {
            "supported_formats": ["jpg", "jpeg", "png", "bmp", "tiff"],
            "max_resolution": [4096, 4096],
            "supports_streaming": False
        }

    async def initialize(self) -> bool:
        """Initialize file source."""
        try:
            self._upload_dir.mkdir(parents=True, exist_ok=True)
            return True
        except Exception as e:
            print(f"Failed to initialize file source: {e}")
            return False

    async def upload_file(self, file_bytes: bytes, filename: str) -> UploadedImage:
        """Upload and process an image file."""
        import uuid
        import hashlib

        # Generate unique filename with safe extension
        ext = Path(filename).suffix.lower() if filename else ""
        allowed_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        if ext not in allowed_exts:
            ext = '.jpg'

        image_uuid = uuid.uuid4().hex
        # Hash of the exact stored bytes — used for traceability/integrity.
        sha256 = hashlib.sha256(file_bytes).hexdigest()
        unique_filename = f"{image_uuid}{ext}"
        filepath = self._upload_dir / unique_filename

        # Ensure upload directory exists
        try:
            self._upload_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise RuntimeError(f"Failed to create upload directory: {e}") from e

        # Write file first, then validate — clean up on failure
        temp_path = None
        try:
            # Write to a temporary name so partially written files don't linger
            temp_path = filepath.with_suffix(filepath.suffix + ".tmp")
            with open(temp_path, 'wb') as f:
                f.write(file_bytes)

            # Validate image content with OpenCV
            image = cv2.imread(str(temp_path))
            if image is None:
                raise ValueError(f"Failed to decode uploaded file as a valid image: {filename}")

            height, width, channels = image.shape

            # Rename temp -> final only after validation succeeds
            temp_path.rename(filepath)

        except Exception:
            # Clean up orphaned temp file on any failure
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise

        # Store metadata
        self._current_image = UploadedImage(
            filename=filename,
            filepath=str(filepath),
            width=width,
            height=height,
            channels=channels,
            format=ext[1:].upper(),
            uuid=image_uuid,
            sha256=sha256,
        )

        # Release previous image data before storing new one
        self._image_data = image

        return self._current_image

    async def capture(self) -> Optional[np.ndarray]:
        """Return the current uploaded image."""
        if self._image_data is not None:
            return self._image_data.copy()
        return None

    async def start_stream(self, callback=None):
        """File source doesn't support streaming."""
        raise NotImplementedError("File source does not support streaming")

    async def stop_stream(self):
        """No-op for file source."""
        pass

    async def close(self):
        """Clear current image data."""
        self._image_data = None
        self._current_image = None

    @property
    def current_image(self) -> Optional[UploadedImage]:
        """Get metadata of currently uploaded image."""
        return self._current_image

    def get_image_path(self) -> Optional[str]:
        """Get path to current image file."""
        if self._current_image:
            return self._current_image.filepath
        return None


class FileSourceManager:
    """Manages multiple uploaded images."""

    def __init__(self):
        self._source: Optional[FileSource] = None

    async def get_or_create_source(self) -> FileSource:
        """Get or create a file source instance."""
        if not self._source:
            self._source = FileSource()
            await self._source.initialize()

        return self._source

    async def upload_image(self, file_bytes: bytes, filename: str) -> dict:
        """Upload an image and return metadata."""
        source = await self.get_or_create_source()
        print(f"DEBUG: FileSourceManager uploading to source at {id(source)}")

        try:
            image_info = await source.upload_file(file_bytes, filename)

            # Return absolute path for cv2.imread compatibility
            import os
            abs_path = os.path.abspath(image_info.filepath)

            return {
                "filename": image_info.filename,
                "original_name": image_info.filename,
                "width": image_info.width,
                "height": image_info.height,
                "format": image_info.format,
                "path": abs_path,
                "uuid": image_info.uuid,
                "sha256": image_info.sha256,
            }
        except Exception as e:
            print(f"ERROR in upload_image: {e}")
            raise
