"""Admin and model management endpoints.

Useful during development to inspect model state and trigger reloads
without restarting the server.
"""

from fastapi import APIRouter
from app.services.inference import registry_singleton

router = APIRouter(tags=["admin"])

@router.post("/models/reload")
def reload_models():
    return registry_singleton.reload()

@router.get("/models/status")
def models_status():
    return registry_singleton.status()

@router.get("/categories")
def get_categories():
    return {"labels": registry_singleton.labels(), "count": len(registry_singleton.labels())}
