"""FastAPI application entry point for Personalized AI Harmony Generator."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as harmony_router

app = FastAPI(
    title="Personalized AI Harmony Generator API",
    version="0.1.0",
    description=(
        "Modular music analysis, Joint Multi-Voice Harmony Generation, "
        "MIDI/WAV export, and Studio playback backend."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(harmony_router)

# Serve built frontend automatically if present (single-port production mode)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
