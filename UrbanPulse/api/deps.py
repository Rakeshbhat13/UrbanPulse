"""Shared application state for the FastAPI backend."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AnalysisResult:
    """Stored result of a single video analysis run."""
    video_id: str = ""
    video_name: str = ""
    annotated_video_path: str = ""
    telemetry: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    status: str = "idle"  # idle | processing | complete | error
    progress: float = 0.0
    error: str = ""


class AppState:
    """Thread-safe singleton holding analysis results."""

    def __init__(self):
        self._lock = threading.Lock()
        self._results: dict[str, AnalysisResult] = {}
        self._current_id: str | None = None
        self._history: list[dict[str, Any]] = []

    def set_result(self, vid: str, result: AnalysisResult):
        with self._lock:
            self._results[vid] = result
            self._current_id = vid

    def get_result(self, vid: str | None = None) -> AnalysisResult | None:
        with self._lock:
            if vid is None:
                vid = self._current_id
            return self._results.get(vid)

    def get_current_id(self) -> str | None:
        with self._lock:
            return self._current_id

    def add_history(self, entry: dict):
        with self._lock:
            self._history.append(entry)

    def get_history(self) -> list[dict]:
        with self._lock:
            return list(self._history)


state = AppState()
