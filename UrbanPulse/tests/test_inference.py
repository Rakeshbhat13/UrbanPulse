"""Unit tests for inference with saved LSTM artifacts."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import inference
from src.video_features import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def artifacts():
    """Load model artifacts if available."""
    model_dir = Path(__file__).resolve().parent.parent / "models"
    model_path = model_dir / "urbanpulse_lstm.keras"
    if not model_path.exists():
        pytest.skip("Trained model artifacts not present")
    return inference.load_artifacts(str(model_dir))


def test_artifacts_loading(artifacts):
    """Verify artifacts contain model, scaler, and config."""
    assert "model" in artifacts
    assert "scaler" in artifacts
    assert "config" in artifacts
    assert "feature_columns" in artifacts["config"]
    assert len(artifacts["config"]["feature_columns"]) == 10
    assert "probability_threshold" in artifacts["config"]


def test_predict_windows_returns_bounded_probabilities(artifacts):
    """Predict windows should return probabilities in [0, 1]."""
    dummy_df = pd.DataFrame(
        np.zeros((60, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    preds = inference.predict_windows(dummy_df, artifacts)
    assert not preds.empty
    assert "window_end_frame" in preds.columns
    assert "probability" in preds.columns
    assert "predicted" in preds.columns
    assert (preds["probability"] >= 0.0).all()
    assert (preds["probability"] <= 1.0).all()
    assert set(preds["predicted"].unique()).issubset({0, 1})


def test_predict_windows_insufficient_frames(artifacts):
    """If frames < sequence_length (30), returns empty DataFrame."""
    dummy_df = pd.DataFrame(
        np.zeros((10, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    preds = inference.predict_windows(dummy_df, artifacts)
    assert preds.empty
