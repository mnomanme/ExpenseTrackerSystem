"""Centralized service configuration using Pydantic settings.

Values can be overridden via environment variables (see field aliases).
"""

from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    """Runtime configuration with env-var aliases.

    Example: `SERVICE_PORT=9090` will override `service_port`.
    """
    service_port: int = Field(8080, alias="SERVICE_PORT")
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    ocr_lang: str = Field("en", alias="OCR_LANG")
    max_image_mb: int = Field(10, alias="MAX_IMAGE_MB")
    categories_version: int = Field(1, alias="CATEGORIES_VERSION")
    models_dir: str = Field("/app/models", alias="MODELS_DIR")
    mock_mode: bool = Field(False, alias="MOCK_MODE")

settings = Settings()
