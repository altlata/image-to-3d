"""Application settings loaded from environment variables / .env.

Input limits are configurable on purpose (plan, week 1 day 1): MVP defaults are
PNG/JPEG, max 10 MB, min 256 px on the shortest edge.
"""
from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Image-to-3D API"
    version: str = "0.1.0"

    # Comma-separated in env: CORS_ORIGINS=http://localhost:5173,https://example.com
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:5173"])

    # Supported input contract
    max_upload_mb: int = Field(default=10, gt=0)
    min_image_edge_px: int = Field(default=256, gt=0)
    allowed_mime_types: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["image/png", "image/jpeg"])

    @field_validator("cors_origins", "allowed_mime_types", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
