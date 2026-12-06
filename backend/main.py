"""FastAPI entrypoint for NoseLab 3D Facial Reconstruction & Interactive Rhinoplasty."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.exports import router as exports_router
from backend.api.jobs import router as jobs_router
from backend.api.models import router as models_router
from backend.api.reconstruction import router as reconstruction_router
from backend.api.uploads import router as uploads_router
from backend.config import get_settings


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.ensure_directories()
    yield


app = FastAPI(
    title="NoseLab — 3D Facial Reconstruction & Interactive Rhinoplasty",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(models_router)
app.include_router(uploads_router)
app.include_router(reconstruction_router)
app.include_router(jobs_router)
app.include_router(exports_router)

# Serve built React bundle when present (e.g. standalone production preview)
_frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _frontend_dist.exists() and _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
