"""System configuration and health routes."""

from __future__ import annotations

import json
import os

from fastapi import APIRouter

router = APIRouter(prefix="/api/system", tags=["system"])

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@router.get("/health")
async def health():
    return {"status": "ok", "system": "UrbanPulse AI Crowd Monitor"}


@router.get("/config")
async def get_config():
    """Return model configuration."""
    config_path = os.path.join(PROJECT_ROOT, "models", "urbanpulse_config.json")
    if not os.path.exists(config_path):
        return {"config": {}}
    with open(config_path) as f:
        return {"config": json.load(f)}


@router.get("/metrics")
async def get_metrics():
    """Return saved evaluation metrics."""
    metrics_path = os.path.join(PROJECT_ROOT, "models", "urbanpulse_eval_metrics.json")
    if not os.path.exists(metrics_path):
        return {"metrics": {}}
    with open(metrics_path) as f:
        return {"metrics": json.load(f)}


@router.get("/info")
async def get_system_info():
    """Return system information for the Settings page."""
    model_path = os.path.join(PROJECT_ROOT, "models", "urbanpulse_lstm.keras")
    yolo_path = os.path.join(PROJECT_ROOT, "yolo11n.pt")

    return {
        "info": {
            "project": "UrbanPulse — AI Crowd Safety Monitor",
            "version": "2.0.0",
            "detector": "YOLO11n (Ultralytics)",
            "tracker": "ByteTrack",
            "classifier": "LSTM Binary Sequence Classifier",
            "features": "10-D Kinematic Feature Vector",
            "sequence_length": 30,
            "dataset": "UMN Unusual Crowd Activity (7,739 frames, 3 scenes)",
            "lstm_model_exists": os.path.exists(model_path),
            "yolo_model_exists": os.path.exists(yolo_path),
            "lstm_model_size_mb": round(os.path.getsize(model_path) / 1024 / 1024, 2) if os.path.exists(model_path) else 0,
        }
    }
