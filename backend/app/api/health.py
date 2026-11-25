"""Liveness and configuration endpoints.

GET /health  -> 200 {"status": "ok", ...}. Liveness only: it does NOT mean the GPU
                worker is ready (that is GET /ready, added in week 4).
GET /api/config -> the public input contract, so the frontend shows the same
                limits the API enforces instead of hard-coding them twice.
"""
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.config import Settings, get_settings

router = APIRouter()
SettingsDep = Annotated[Settings, Depends(get_settings)]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


class InputContract(BaseModel):
    max_upload_mb: int
    min_image_edge_px: int
    allowed_mime_types: list[str]


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(status="ok", service=settings.app_name, version=settings.version)


@router.get("/api/config", response_model=InputContract, tags=["config"])
def input_contract(settings: SettingsDep) -> InputContract:
    return InputContract(
        max_upload_mb=settings.max_upload_mb,
        min_image_edge_px=settings.min_image_edge_px,
        allowed_mime_types=settings.allowed_mime_types,
    )
