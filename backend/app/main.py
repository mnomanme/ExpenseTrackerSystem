"""FastAPI application bootstrap.

- Creates the app instance and registers middleware/routers.
- Exposes a simple `/healthz` endpoint that also surfaces model status
  for quick diagnostics during local/dev runs.
"""

from fastapi import FastAPI
from app.settings import settings
from app.middleware import setup_cors, request_id_middleware
from app.services.inference import ModelRegistry
from app.routers.extract import router as extract_router
from app.routers.admin import router as admin_router

app = FastAPI(title="Expense Extractor API", version="v1")

registry = ModelRegistry(models_dir=settings.models_dir)
setup_cors(app)
app.middleware('http')(request_id_middleware)

@app.get("/healthz")
def healthz():
    return {
        "ok": True,
        "models_loaded": registry.status(),
        "config": {
            "ocr_lang": settings.ocr_lang,
            "max_image_mb": settings.max_image_mb,
            "categories_version": settings.categories_version,
            "mock_mode": settings.mock_mode
        }
    }

app.include_router(extract_router, prefix="/v1")
app.include_router(admin_router)
