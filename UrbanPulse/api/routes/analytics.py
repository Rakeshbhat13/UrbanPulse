"""Analytics and telemetry routes."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.deps import state

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/telemetry/{video_id}")
async def get_telemetry(video_id: str):
    """Return telemetry data for charting."""
    result = state.get_result(video_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "Not found"})
    return {"telemetry": result.telemetry, "metadata": result.metadata}


@router.get("/summary/{video_id}")
async def get_summary(video_id: str):
    """Return computed analytics summary."""
    result = state.get_result(video_id)
    if not result or result.status != "complete":
        return JSONResponse(status_code=404, content={"error": "Analysis not complete"})

    tele = result.telemetry
    if not tele:
        return {"summary": {}}

    counts = [r.get("person_count", 0) for r in tele]
    speeds = [r.get("avg_speed", 0) for r in tele]
    probs = [r.get("anomaly_probability", 0) for r in tele]

    return {
        "summary": {
            "total_frames": len(tele),
            "max_crowd": max(counts) if counts else 0,
            "avg_crowd": round(sum(counts) / len(counts), 1) if counts else 0,
            "avg_speed": round(sum(speeds) / len(speeds), 1) if speeds else 0,
            "max_speed": round(max(r.get("max_speed", 0) for r in tele), 1),
            "peak_anomaly_score": round(max(probs), 4) if probs else 0,
            "events_count": len(result.events),
            "has_anomaly": any(s == "ABNORMAL_MOVEMENT" for s in result.statuses),
            "duration_sec": result.metadata.get("duration_sec", 0),
            "fps": result.metadata.get("fps", 30),
            "inference_time_sec": result.metadata.get("inference_time_sec", 0),
        }
    }
