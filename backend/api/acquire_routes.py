"""
Image Acquisition API Routes
"""

import logging
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """Upload an image file for analysis."""
    try:
        logger.info("Received file upload request: %s", file.filename)

        # Read file content
        contents = await file.read()
        logger.debug("File size: %d bytes", len(contents))

        # Validate upload size (max 50 MB)
        from common.security import validate_upload_size, validate_image_magic, sanitize_image_extension

        validate_upload_size(contents)
        fmt = validate_image_magic(contents)
        logger.info("Validated image format: %s", fmt)

        from acquire.file_source import FileSourceManager

        manager = FileSourceManager()

        # Preserve the user's original filename for display/metadata. The
        # on-disk storage name is generated independently (UUID) inside
        # FileSource, so this name is never used in a filesystem path.
        safe_ext = sanitize_image_extension(file.filename or "upload.jpg")
        display_name = file.filename or f"uploaded_file{safe_ext}"

        result = await manager.upload_image(contents, display_name)

        logger.info("Upload successful: %s", result["path"])

        return {
            "success": True,
            "message": "Image uploaded successfully",
            **result,
        }

    except ValueError as e:
        # Validation errors (size limit, bad format) -> 400
        logger.warning("Upload validation failed: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed with unexpected error")
        raise HTTPException(status_code=500, detail="Image upload failed. Please try again.")


@router.get("/image/{filename}")
async def get_image(filename: str):
    """Serve an uploaded (or LUT-converted) image file for display.

    The filename must resolve to a file inside the uploads directory;
    anything else is rejected.
    """
    try:
        from common.security import AllowedPathValidator, get_uploads_dir

        uploads_dir = get_uploads_dir()
        resolved = AllowedPathValidator(uploads_dir).validate(str(uploads_dir / filename))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    path = Path(resolved)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")

    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
    }
    media_type = media_types.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type)


@router.get("/sources")
async def list_sources():
    """List available image sources (cameras, etc.)."""
    return {
        "sources": [
            {"id": "file", "name": "File Upload", "type": "file", "available": True}
        ]
    }


@router.post("/stream/start/{source_id}")
async def start_stream(source_id: str):
    """Start streaming from a camera source."""
    return {"message": f"Stream started for {source_id}"}


@router.post("/stream/stop/{source_id}")
async def stop_stream(source_id: str):
    """Stop streaming from a camera source."""
    return {"message": f"Stream stopped for {source_id}"}
