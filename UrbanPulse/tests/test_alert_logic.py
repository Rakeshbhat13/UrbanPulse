"""Tests for temporal persistence, debounce, and safety nomenclature in alert logic."""

import pytest

from src.alert import (
    AlertEvent,
    AlertState,
    finalize,
    format_timestamp,
    get_crowd_density_status,
    run_alert_pipeline,
    update_alert,
)


def test_isolated_spike_does_not_alert():
    """A single high-probability window must NOT raise an alert."""
    state = AlertState()
    status1 = update_alert(state, frame=10, probability=0.9, threshold=0.5, raise_after=3)
    status2 = update_alert(state, frame=15, probability=0.2, threshold=0.5, raise_after=3)

    assert status1 == "NORMAL"
    assert status2 == "NORMAL"
    assert not state.active
    assert len(state.events) == 0


def test_persistent_positive_triggers_and_clears_alert():
    """Three consecutive positives raise alert; three consecutive negatives clear it."""
    state = AlertState()
    # 3 consecutive positives:
    s1 = update_alert(state, frame=10, probability=0.8, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)
    s2 = update_alert(state, frame=15, probability=0.85, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)
    s3 = update_alert(state, frame=20, probability=0.95, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)

    assert s1 == "NORMAL"
    assert s2 == "NORMAL"
    assert s3 == "ABNORMAL_MOVEMENT"
    assert state.active
    assert state.alert_start_frame == 20
    assert state.peak_score == 0.95

    # 2 negatives: still active
    s4 = update_alert(state, frame=25, probability=0.1, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)
    s5 = update_alert(state, frame=30, probability=0.1, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)
    assert s4 == "ABNORMAL_MOVEMENT"
    assert s5 == "ABNORMAL_MOVEMENT"
    assert state.active

    # 3rd negative: cleared
    s6 = update_alert(state, frame=35, probability=0.1, threshold=0.5, raise_after=3, clear_after=3, fps=30.0)
    assert s6 == "NORMAL"
    assert not state.active
    assert len(state.events) == 1
    ev = state.events[0]
    assert ev.start_frame == 20
    assert ev.end_frame == 35
    assert ev.peak_score == 0.95
    assert ev.event_type == "Potentially Abnormal Movement"
    assert ev.review_status == "Pending Review"
    assert ev.duration_sec == pytest.approx((35 - 20) / 30.0, rel=1e-2)


def test_run_alert_pipeline():
    """Test full alert pipeline helper function with timing metadata."""
    frames = [10, 15, 20, 25, 30, 35, 40]
    probs = [0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    statuses, events = run_alert_pipeline(frames, probs, threshold=0.5, raise_after=3, clear_after=2, fps=10.0)

    assert statuses[0] == "NORMAL"
    assert statuses[1] == "NORMAL"
    assert statuses[2] == "NORMAL"
    assert statuses[3] == "ABNORMAL_MOVEMENT"
    assert len(events) >= 1
    d = events[0].to_dict()
    assert "start_time" in d
    assert "end_time" in d
    assert "duration_sec" in d
    assert d["event_type"] == "Potentially Abnormal Movement"


def test_format_timestamp():
    """Verify timestamp formatting."""
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(125.7) == "02:05"


def test_crowd_density_separation():
    """High crowd count should NOT trigger movement alerts."""
    # Person count of 50 is high density
    status = get_crowd_density_status(50)
    assert status == "HIGH_DENSITY"

    # But low movement score means normal movement status
    state = AlertState()
    mov_status = update_alert(state, frame=0, probability=0.05, threshold=0.5)
    assert mov_status == "NORMAL"
