"""Alert and incident routes."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.deps import state

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("/events/{video_id}")
async def get_events(video_id: str):
    """Return alert events for a video analysis."""
    result = state.get_result(video_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "Not found"})
    return {"events": result.events, "statuses": result.statuses}


@router.get("/history")
async def get_history():
    """Return incident history across all analyses."""
    return {"history": state.get_history()}
