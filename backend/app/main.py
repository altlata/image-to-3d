"""FastAPI application entrypoint.

Week 1: GET /health
Week 4: mount jobs router, CORS, settings.
"""
from fastapi import FastAPI

app = FastAPI(title="Image-to-3D API", version="0.0.0")

# TODO(week 1): include health router
# TODO(week 4): include jobs router, configure CORS from settings
