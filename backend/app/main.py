"""FastAPI application entrypoint.

Run locally:  uvicorn app.main:app --reload --port 8000   (from backend/)
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # known origins only, never "*"
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    # TODO(week 4): include jobs router and GET /ready
    return app


app = create_app()
