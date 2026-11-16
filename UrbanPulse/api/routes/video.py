"""Video upload, analysis, and streaming routes."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid

from fastapi import APIRouter, UploadFile, File, Query
from fastapi.responses import FileResponse, JSONResponse

from api.deps import state, AnalysisResult

router = APIRouter(prefix="/api/video", tags=["video"])

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def _run_analysis(video_id: str, tmp_path: str, threshold: float,
                  raise_after: int, clear_after: int, frame_skip: int):
    """Background thread for video analysis."""
    try:
        import sys
        sys.path.insert(0, PROJECT_ROOT)
        from src import pipeline

        result = state.get_result(video_id)
        result.status = "processing"

        def on_progress(frac: float):
            result.progress = min(frac, 1.0)

        pr = pipeline.process_video(
            video_path=tmp_path,
            output_dir=OUTPUT_DIR,
            threshold=threshold,
            raise_after=raise_after,
            clear_after=clear_after,
            frame_skip=frame_skip,
            progress_callback=on_progress,
        )

        telemetry_records = pr.telemetry.to_dict(orient="records") if not pr.telemetry.empty else []
        event_records = [e.to_dict() if hasattr(e, "to_dict") else {"start_frame": e.start_frame, "end_frame": e.end_frame, "peak_score": e.peak_score} for e in pr.events]

        result.annotated_video_path = pr.annotated_video_path
        result.telemetry = telemetry_records
        result.events = event_records
        result.statuses = pr.statuses
        result.metadata = pr.metadata
        result.status = "complete"
        result.progress = 1.0

        state.add_history({
            "video_id": video_id,
            "video_name": result.video_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "events_count": len(event_records),
            "duration_sec": pr.metadata.get("duration_sec", 0),
            "max_people": max((r.get("person_count", 0) for r in telemetry_records), default=0),
            "has_anomaly": any(s == "ABNORMAL_MOVEMENT" for s in pr.statuses),
        })

    except Exception as exc:
        result = state.get_result(video_id)
        if result:
            result.status = "error"
            result.error = str(exc)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/upload")
async def upload_and_analyze(
    file: UploadFile = File(...),
    threshold: float = Query(0.9354),
    raise_after: int = Query(3),
    clear_after: int = Query(3),
    frame_skip: int = Query(2),
):
    """Upload a video and start background analysis."""
    video_id = uuid.uuid4().hex[:12]
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)
    with open(tmp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    ar = AnalysisResult(video_id=video_id, video_name=file.filename, status="processing")
    state.set_result(video_id, ar)

    thread = threading.Thread(
        target=_run_analysis,
        args=(video_id, tmp_path, threshold, raise_after, clear_after, frame_skip),
        daemon=True,
    )
    thread.start()

    return {"video_id": video_id, "status": "processing"}


@router.get("/status/{video_id}")
async def get_status(video_id: str):
    """Poll analysis progress."""
    result = state.get_result(video_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "Not found"})
    return {
        "video_id": video_id,
        "status": result.status,
        "progress": round(result.progress, 3),
        "error": result.error,
    }


@router.get("/result/{video_id}")
async def get_result(video_id: str):
    """Get full analysis result."""
    result = state.get_result(video_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "Not found"})
    if result.status != "complete":
        return {"status": result.status, "progress": result.progress}

    return {
        "video_id": video_id,
        "status": "complete",
        "video_name": result.video_name,
        "telemetry": result.telemetry,
        "events": result.events,
        "statuses": result.statuses,
        "metadata": result.metadata,
    }


@router.get("/stream/{video_id}")
async def stream_video(video_id: str):
    """Serve the annotated video file."""
    result = state.get_result(video_id)
    if not result or not result.annotated_video_path:
        return JSONResponse(status_code=404, content={"error": "Video not available"})
    if not os.path.exists(result.annotated_video_path):
        return JSONResponse(status_code=404, content={"error": "File missing"})
    return FileResponse(result.annotated_video_path, media_type="video/mp4")


@router.get("/frame/{video_id}")
async def get_frame(video_id: str, index: int = Query(0)):
    """Extract and return a single frame as JPEG."""
    import cv2

    result = state.get_result(video_id)
    if not result or not result.annotated_video_path:
        return JSONResponse(status_code=404, content={"error": "Video not available"})

    cap = cv2.VideoCapture(result.annotated_video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return JSONResponse(status_code=404, content={"error": "Frame not found"})

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    from fastapi.responses import Response
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.get("/sample-videos")
async def list_sample_videos():
    """List available sample/output videos."""
    data_dir = os.path.join(PROJECT_ROOT, "data")
    output_dir = OUTPUT_DIR
    videos = []
    for d, label in [(data_dir, "sample"), (output_dir, "analyzed")]:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    videos.append({"name": f, "type": label, "path": os.path.join(d, f)})
    return {"videos": videos}
