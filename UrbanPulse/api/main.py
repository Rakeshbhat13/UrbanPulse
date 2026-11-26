"""UrbanPulse FastAPI backend.

Wraps existing src/ modules (pipeline, alert, inference) into a REST API
that the React premium dashboard consumes.
"""

from __future__ import annotations

import os
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Ensure project root is on sys.path so `from src import ...` works
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("KERAS_HOME", os.path.join(PROJECT_ROOT, ".keras"))
os.makedirs(os.path.join(PROJECT_ROOT, ".keras"), exist_ok=True)

from api.routes import video, analytics, alerts, system  # noqa: E402

app = FastAPI(
    title="UrbanPulse API",
    description="AI-Powered Crowd Safety Monitoring Backend",
    version="2.0.0",
)

# CORS for React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(video.router)
app.include_router(analytics.router)
app.include_router(alerts.router)
app.include_router(system.router)

# Serve output videos as static files
outputs_dir = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(outputs_dir, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=outputs_dir), name="outputs")

# Serve React static assets
web_dist = os.path.join(PROJECT_ROOT, "web", "dist")
assets_dir = os.path.join(web_dist, "assets")
if os.path.isdir(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/api")
async def api_root():
    return {
        "name": "UrbanPulse API",
        "version": "2.0.0",
        "endpoints": ["/api/system/health", "/api/video/upload", "/api/analytics", "/api/alerts"],
    }


# Catch-all route for SPA client-side routing
@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    file_path = os.path.join(web_dist, full_path)
    if os.path.isfile(file_path):
        return FileResponse(file_path)
    index_path = os.path.join(web_dist, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "ok", "message": "UrbanPulse API is active. Web dashboard not compiled."}
