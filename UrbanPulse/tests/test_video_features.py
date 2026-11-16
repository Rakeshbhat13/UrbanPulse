"""Unit tests for crowd movement feature extraction and tracking robustness.

Tests verify:
- Speed calculation in pixels/sec across consecutive frames
- Broken track handling (frame gaps > 1 must yield NaN speed)
- Tracking ID switch safety (no cross-person differencing)
- Cross-clip isolation (no cross-clip differencing)
- Flow consistency and direction variation (circular statistics)
- Frame aggregation and missing frame handling
"""

import numpy as np
import pandas as pd
import pytest

from src import video_features


def test_consecutive_movement_speed_and_direction():
    """Verify displacement, speed in px/s, and direction components."""
    fps = 30.0
    # Person 1 moves 30 px in x, 40 px in y over 1 frame (dist = 50 px)
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 1, "frame": 1, "center_x": 130.0, "center_y": 140.0},
    ])
    result = video_features.compute_person_movement(df, fps=fps)

    # First frame has no previous point
    assert np.isnan(result.iloc[0]["speed"])
    # Second frame: distance = 50 px, speed = 50 * 30 = 1500 px/s
    assert np.isclose(result.iloc[1]["distance"], 50.0)
    assert np.isclose(result.iloc[1]["speed"], 1500.0)
    assert np.isclose(result.iloc[1]["dir_sin"], 40.0 / 50.0)
    assert np.isclose(result.iloc[1]["dir_cos"], 30.0 / 50.0)


def test_broken_track_frame_gap_yields_nan():
    """If a track is dropped and resumes after gap > 1, speed must be NaN."""
    fps = 30.0
    # Person 1 observed at frame 0, then track lost until frame 5 (gap = 5)
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 1, "frame": 5, "center_x": 500.0, "center_y": 500.0},
        {"clip_id": 1, "person_id": 1, "frame": 6, "center_x": 510.0, "center_y": 500.0},
    ])
    result = video_features.compute_person_movement(df, fps=fps)

    # Frame 0: first observation -> NaN
    assert np.isnan(result.iloc[0]["speed"])
    # Frame 5: gap is 5 frames -> must NOT compute teleport speed
    assert np.isnan(result.iloc[1]["speed"])
    # Frame 6: gap is 1 frame -> consecutive, valid speed = 10 px * 30 fps = 300 px/s
    assert np.isclose(result.iloc[2]["speed"], 300.0)


def test_tracking_id_isolation():
    """Different person IDs at consecutive frames must NOT difference each other."""
    fps = 30.0
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 2, "frame": 1, "center_x": 300.0, "center_y": 300.0},
    ])
    result = video_features.compute_person_movement(df, fps=fps)

    # Both are initial observations for their respective person IDs -> both NaN
    assert result["speed"].isna().all()


def test_cross_clip_isolation():
    """Same person_id across two clips must NOT be differenced."""
    fps = 30.0
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 624, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 2, "person_id": 1, "frame": 625, "center_x": 500.0, "center_y": 500.0},
    ])
    result = video_features.compute_person_movement(df, fps=fps)

    # Must not difference across clips even though person_id is 1 in both
    assert result["speed"].isna().all()


def test_aggregate_frame_features_metrics():
    """Verify aggregated crowd metrics: count, avg, median, max, flow consistency."""
    fps = 30.0
    # Two people in frame 1, moving right with speeds 100 and 300 px/s
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 0, "center_x": 100.0, "center_y": 200.0},
        {"clip_id": 1, "person_id": 1, "frame": 1, "center_x": 110.0, "center_y": 200.0}, # +10 px
        {"clip_id": 1, "person_id": 2, "frame": 0, "center_x": 200.0, "center_y": 200.0},
        {"clip_id": 1, "person_id": 2, "frame": 1, "center_x": 230.0, "center_y": 200.0}, # +30 px
    ])
    movement = video_features.compute_person_movement(df, fps=fps)
    agg = video_features.aggregate_frame_features(movement)

    # Frame 1 should aggregate both people
    f1 = agg[agg["frame"] == 1].iloc[0]
    assert f1["person_count"] == 2
    assert np.isclose(f1["avg_speed"], (300.0 + 900.0) / 2.0)
    assert np.isclose(f1["median_speed"], (300.0 + 900.0) / 2.0)
    assert np.isclose(f1["max_speed"], 900.0)
    # Both moving purely in positive x direction (angle 0) -> flow_consistency = 1.0
    assert np.isclose(f1["flow_consistency"], 1.0)
    assert np.isclose(f1["direction_variation"], 0.0)


def test_divergent_flow_direction_variation():
    """Divergent directions should yield low flow consistency and high variation."""
    fps = 30.0
    # 4 people moving in 4 opposing cardinal directions
    df = pd.DataFrame([
        {"clip_id": 1, "person_id": 1, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 1, "frame": 1, "center_x": 110.0, "center_y": 100.0}, # Right
        {"clip_id": 1, "person_id": 2, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 2, "frame": 1, "center_x": 90.0,  "center_y": 100.0}, # Left
        {"clip_id": 1, "person_id": 3, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 3, "frame": 1, "center_x": 100.0, "center_y": 110.0}, # Down
        {"clip_id": 1, "person_id": 4, "frame": 0, "center_x": 100.0, "center_y": 100.0},
        {"clip_id": 1, "person_id": 4, "frame": 1, "center_x": 100.0, "center_y": 90.0},  # Up
    ])
    movement = video_features.compute_person_movement(df, fps=fps)
    agg = video_features.aggregate_frame_features(movement)

    f1 = agg[agg["frame"] == 1].iloc[0]
    # Sum of opposing vectors cancels to 0 -> flow consistency is 0, variation is 1.0
    assert np.isclose(f1["flow_consistency"], 0.0, atol=1e-5)
    assert np.isclose(f1["direction_variation"], 1.0, atol=1e-5)


def test_reindex_and_count_delta():
    """Verify gap-filling and count delta computation."""
    features = pd.DataFrame({
        "frame": [0, 2],
        "person_count": [5, 10],
    })
    reindexed = video_features.reindex_to_all_frames(features, total_frames=4)
    assert len(reindexed) == 4
    assert reindexed.iloc[1]["person_count"] == 0  # Frame 1 filled with 0

    with_delta = video_features.add_count_features(reindexed)
    assert "count_delta" in with_delta.columns
    assert "count_delta_abs_3" in with_delta.columns
    # Frame 0 delta is 0
    assert with_delta.iloc[0]["count_delta"] == 0
    # Frame 1: 0 - 5 = -5
    assert with_delta.iloc[1]["count_delta"] == -5
    # Frame 2: 10 - 0 = 10
    assert with_delta.iloc[2]["count_delta"] == 10
