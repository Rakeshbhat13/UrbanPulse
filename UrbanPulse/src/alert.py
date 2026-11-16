"""Alert logic: temporal persistence and debounce for abnormal movement warnings.

State machine prevents false alarms from isolated spikes by requiring `raise_after`
consecutive windows above threshold before triggering an alert, and `clear_after`
consecutive windows below threshold before clearing.

Strictly adheres to project safety nomenclature:
- Uses 'Potentially Abnormal Movement' instead of claiming confirmed emergencies.
- Keeps crowd density (head count) separate from movement anomaly scoring.
"""

from dataclasses import asdict, dataclass, field


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS string."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


@dataclass
class AlertEvent:
    """A single persistent crowd anomaly event interval."""
    start_frame: int
    end_frame: int
    peak_score: float = 0.0
    start_time_sec: float = 0.0
    end_time_sec: float = 0.0
    event_type: str = "Potentially Abnormal Movement"
    review_status: str = "Pending Review"

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_time_sec - self.start_time_sec)

    @property
    def start_time_str(self) -> str:
        return format_timestamp(self.start_time_sec)

    @property
    def end_time_str(self) -> str:
        return format_timestamp(self.end_time_sec)

    def to_dict(self) -> dict:
        """Convert event to dictionary for tabular displays and CSV exports."""
        d = asdict(self)
        d["duration_sec"] = round(self.duration_sec, 2)
        d["start_time"] = self.start_time_str
        d["end_time"] = self.end_time_str
        return d


@dataclass
class AlertState:
    """Mutable state for the debounced alert tracker."""
    active: bool = False
    positive_run: int = 0
    negative_run: int = 0
    alert_start_frame: int | None = None
    peak_score: float = 0.0
    events: list[AlertEvent] = field(default_factory=list)


def update_alert(
    state: AlertState,
    frame: int,
    probability: float,
    threshold: float,
    raise_after: int = 3,
    clear_after: int = 3,
    fps: float = 30.0,
) -> str:
    """Process one prediction window and return current status.

    Returns one of: "NORMAL", "ABNORMAL_MOVEMENT".
    """
    is_positive = probability >= threshold

    if not state.active:
        state.positive_run = state.positive_run + 1 if is_positive else 0
        if state.positive_run >= raise_after:
            state.active = True
            state.alert_start_frame = frame
            state.negative_run = 0
            state.peak_score = float(probability)
    else:
        if is_positive:
            state.negative_run = 0
            state.peak_score = max(state.peak_score, float(probability))
        else:
            state.negative_run += 1

        if state.negative_run >= clear_after:
            start_f = state.alert_start_frame if state.alert_start_frame is not None else frame
            state.events.append(AlertEvent(
                start_frame=start_f,
                end_frame=frame,
                peak_score=round(state.peak_score, 4),
                start_time_sec=round(start_f / fps, 2),
                end_time_sec=round(frame / fps, 2),
                event_type="Potentially Abnormal Movement",
                review_status="Pending Review",
            ))
            state.active = False
            state.alert_start_frame = None
            state.positive_run = 0
            state.negative_run = 0
            state.peak_score = 0.0

    return "ABNORMAL_MOVEMENT" if state.active else "NORMAL"


def finalize(state: AlertState, last_frame: int, fps: float = 30.0) -> list[AlertEvent]:
    """Close any open alert at the end of the video stream."""
    if state.active and state.alert_start_frame is not None:
        state.events.append(AlertEvent(
            start_frame=state.alert_start_frame,
            end_frame=last_frame,
            peak_score=round(state.peak_score, 4),
            start_time_sec=round(state.alert_start_frame / fps, 2),
            end_time_sec=round(last_frame / fps, 2),
            event_type="Potentially Abnormal Movement",
            review_status="Pending Review",
        ))
        state.active = False
    return state.events


def run_alert_pipeline(
    frames: list[int],
    probabilities: list[float],
    threshold: float,
    raise_after: int = 3,
    clear_after: int = 3,
    fps: float = 30.0,
) -> tuple[list[str], list[AlertEvent]]:
    """Run the alert persistence pipeline over a sequence of predictions.

    Returns (statuses, events).
    """
    state = AlertState()
    statuses = []
    for frame, prob in zip(frames, probabilities):
        status = update_alert(state, frame, prob, threshold, raise_after, clear_after, fps=fps)
        statuses.append(status)
    events = finalize(state, frames[-1] if frames else 0, fps=fps)
    return statuses, events


def get_crowd_density_status(person_count: int, high_density_threshold: int = 25) -> str:
    """Classify crowd density strictly separate from movement anomaly detection."""
    if person_count >= high_density_threshold:
        return "HIGH_DENSITY"
    elif person_count >= 10:
        return "MODERATE_DENSITY"
    return "LOW_DENSITY"
