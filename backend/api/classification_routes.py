"""
Classification Rules API Routes
"""

import logging
from fastapi import APIRouter, HTTPException
from typing import List, Optional
from pydantic import BaseModel, Field

router = APIRouter()
logger = logging.getLogger(__name__)


class ClassificationRuleRequest(BaseModel):
    id: str
    name: str
    conditions: str
    color: str = "#FF0000"
    opacity: float = 0.5
    priority: int = 0


class SaveClassificationConfigRequest(BaseModel):
    name: str
    description: str = ""
    rules: List[ClassificationRuleRequest] = []
    default_overlay_opacity: float = 0.5
    default_segmentation_type: str = "radial_13"


@router.get("/configs")
async def list_configs():
    """List all classification config files."""
    try:
        from config.classification_manager import get_classification_manager

        mgr = get_classification_manager()
        return {"success": True, "configs": mgr.list_configs()}
    except Exception as e:
        logger.exception("Failed to list classification configs")
        raise HTTPException(status_code=500, detail="Failed to list configs.")


@router.get("/configs/{config_id}")
async def get_config(config_id: str):
    """Get a classification config by ID."""
    try:
        from config.classification_manager import get_classification_manager

        mgr = get_classification_manager()
        config = mgr.load_config(config_id)
        if not config:
            raise HTTPException(
                status_code=404, detail=f"Config '{config_id}' not found"
            )
        return {"success": True, "config": config.to_dict()}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to get classification config '%s'", config_id)
        raise HTTPException(status_code=500, detail="Failed to load config.")


@router.post("/configs/{config_id}")
async def save_config(config_id: str, request: SaveClassificationConfigRequest):
    """Save or update a classification config."""
    try:
        from config.classification_manager import (
            get_classification_manager,
            ClassificationConfig,
            ClassificationRule,
        )

        mgr = get_classification_manager()

        rules = [
            ClassificationRule(
                id=r.id,
                name=r.name,
                conditions=r.conditions,
                color=r.color,
                opacity=r.opacity,
                priority=r.priority,
            )
            for r in request.rules
        ]

        config = ClassificationConfig(
            name=request.name or config_id,
            description=request.description,
            rules=rules,
            default_overlay_opacity=request.default_overlay_opacity,
            default_segmentation_type=request.default_segmentation_type,
        )

        success = mgr.save_config(config_id, config)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to save config")

        return {
            "success": True,
            "message": f"Config '{config_id}' saved",
            "config_id": config_id,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to save classification config '%s'", config_id)
        raise HTTPException(
            status_code=500, detail="Failed to save config. Please try again."
        )


@router.delete("/configs/{config_id}")
async def delete_config(config_id: str):
    """Delete a classification config."""
    try:
        from config.classification_manager import get_classification_manager

        mgr = get_classification_manager()
        success = mgr.delete_config(config_id)
        if not success:
            raise HTTPException(status_code=404, detail="Config not found")
        return {"success": True, "message": f"Config '{config_id}' deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to delete classification config '%s'", config_id)
        raise HTTPException(status_code=500, detail="Failed to delete config.")
