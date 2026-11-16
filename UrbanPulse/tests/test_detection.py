"""Unit tests for YOLO11n person detection and ByteTrack tracking interfaces."""

from pathlib import Path

import numpy as np
import pytest
from ultralytics import YOLO


@pytest.fixture(scope="module")
def yolo_model():
    """Load lightweight pretrained YOLO11n model once for tests."""
    model_path = Path(__file__).resolve().parent.parent / "yolo11n.pt"
    return YOLO(str(model_path) if model_path.exists() else "yolo11n.pt")


def test_yolo_model_classes(yolo_model):
    """Verify YOLO11n contains person class as class 0."""
    assert yolo_model.names[0] == "person"
    assert len(yolo_model.names) == 80


def test_yolo_detection_on_dummy_frame(yolo_model):
    """Verify YOLO detection executes on a valid numpy image array."""
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    results = yolo_model(dummy_frame, classes=[0], verbose=False, conf=0.3)
    assert len(results) == 1
    boxes = results[0].boxes
    # On black image, detections should be 0 or contain only person class (0)
    if boxes is not None and len(boxes) > 0:
        classes = boxes.cls.cpu().numpy().astype(int)
        assert np.all(classes == 0)


def test_bytetrack_tracking_interface(yolo_model):
    """Verify ByteTrack tracking pipeline executes with persist=True."""
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    results = yolo_model.track(
        dummy_frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        verbose=False,
        conf=0.3,
    )
    assert len(results) == 1
    assert hasattr(results[0], "boxes")
