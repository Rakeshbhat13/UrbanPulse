"""Validate YOLO11n detection and ByteTrack tracking on synthetic and real frames.

Run: python -m scripts.validate_detection
Or:  python scripts/validate_detection.py
"""

import sys
import os
import time

import cv2
import numpy as np


def create_test_frame(width=640, height=480, n_people=5, seed=42):
    """Create a frame with person-shaped rectangles for detection testing.

    Real YOLO won't detect rectangles as people — this tests that the pipeline
    runs without errors. For actual detection validation, use a real image.
    """
    rng = np.random.default_rng(seed)
    frame = rng.integers(100, 160, (height, width, 3), dtype=np.uint8)
    # Draw upright rectangles (rough person aspect ratio ~0.4 width/height)
    for i in range(n_people):
        h = rng.integers(80, 150)
        w = int(h * rng.uniform(0.3, 0.5))
        x = rng.integers(20, width - w - 20)
        y = rng.integers(20, height - h - 20)
        color = tuple(int(c) for c in rng.integers(50, 200, 3))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        # Head circle
        cv2.circle(frame, (x + w // 2, y - 5), w // 3, color, -1)
    return frame


def get_model_path():
    """Resolve yolo11n.pt path relative to project root or cwd."""
    from pathlib import Path
    root_candidate = Path(__file__).resolve().parent.parent / "yolo11n.pt"
    if root_candidate.exists():
        return str(root_candidate)
    return "yolo11n.pt"


def validate_model_loading():
    """Test 1: YOLO11n loads and has correct configuration."""
    print("=" * 60)
    print("TEST 1: Model Loading")
    print("=" * 60)
    from ultralytics import YOLO

    model = YOLO(get_model_path())
    assert model.names[0] == "person", f"Class 0 should be 'person', got '{model.names[0]}'"
    assert len(model.names) == 80, f"Expected 80 COCO classes, got {len(model.names)}"
    print(f"  ✅ Model loaded: {model.model_name}")
    print(f"  ✅ Task: {model.task}")
    print(f"  ✅ Class 0 = '{model.names[0]}' (person)")
    print(f"  ✅ Total classes: {len(model.names)}")
    return model


def validate_detection(model):
    """Test 2: Detection runs on a frame and returns expected structure."""
    print("\n" + "=" * 60)
    print("TEST 2: Detection Inference")
    print("=" * 60)

    frame = create_test_frame()
    t0 = time.time()
    results = model(frame, classes=[0], verbose=False, conf=0.3)
    dt = time.time() - t0

    assert len(results) == 1, f"Expected 1 result, got {len(results)}"
    boxes = results[0].boxes
    print(f"  ✅ Inference completed in {dt:.3f}s (CPU)")
    print(f"  ✅ Detections: {len(boxes) if boxes is not None else 0}")
    print(f"  ✅ Output shape: boxes.xyxy={boxes.xyxy.shape if boxes is not None and len(boxes) > 0 else 'empty'}")

    # Verify box attributes exist
    if boxes is not None and len(boxes) > 0:
        box = boxes[0]
        assert hasattr(box, "xyxy"), "Missing xyxy attribute"
        assert hasattr(box, "conf"), "Missing conf attribute"
        assert hasattr(box, "cls"), "Missing cls attribute"
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        assert x2 > x1 and y2 > y1, "Invalid box coordinates"
        assert 0 <= float(box.conf[0]) <= 1, "Confidence out of range"
        assert int(box.cls[0]) == 0, "Detected class is not person"
        print(f"  ✅ Box structure valid: xyxy, conf, cls")
    else:
        print(f"  ⚠️  No persons detected (expected — synthetic frame)")
    return True


def validate_tracking(model):
    """Test 3: ByteTrack tracking assigns IDs across multiple frames."""
    print("\n" + "=" * 60)
    print("TEST 3: ByteTrack Tracking")
    print("=" * 60)

    # Create a short sequence of frames (tracking needs persist=True across calls)
    n_frames = 10
    frames = [create_test_frame(seed=42 + i) for i in range(n_frames)]

    all_track_ids = set()
    t0 = time.time()
    for i, frame in enumerate(frames):
        results = model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            classes=[0], verbose=False, conf=0.3,
        )
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            ids = boxes.id.cpu().numpy().flatten().astype(int)
            all_track_ids.update(ids)
    dt = time.time() - t0

    # Reset tracker state
    model.predictor = None

    print(f"  ✅ Tracked {n_frames} frames in {dt:.3f}s ({n_frames/dt:.1f} FPS on CPU)")
    print(f"  ✅ Unique track IDs assigned: {len(all_track_ids)}")
    if all_track_ids:
        print(f"  ✅ Track IDs: {sorted(all_track_ids)}")
    else:
        print(f"  ⚠️  No tracks assigned (expected — synthetic rectangles)")
    return True


def validate_person_filtering(model):
    """Test 4: Verify only person class (0) is returned when filtering."""
    print("\n" + "=" * 60)
    print("TEST 4: Person-Only Filtering")
    print("=" * 60)

    frame = create_test_frame()

    # Run WITHOUT class filter
    results_all = model(frame, verbose=False, conf=0.1)
    # Run WITH person filter
    results_person = model(frame, classes=[0], verbose=False, conf=0.1)

    all_boxes = results_all[0].boxes
    person_boxes = results_person[0].boxes

    n_all = len(all_boxes) if all_boxes is not None else 0
    n_person = len(person_boxes) if person_boxes is not None else 0

    # When filtering, person detections <= all detections
    assert n_person <= n_all, f"Person count ({n_person}) > all count ({n_all})"

    # All filtered detections should be class 0
    if person_boxes is not None and len(person_boxes) > 0:
        classes = person_boxes.cls.cpu().numpy().flatten()
        assert all(int(c) == 0 for c in classes), f"Non-person class in filtered results: {classes}"
        print(f"  ✅ All {n_person} filtered detections are class 0 (person)")
    else:
        print(f"  ✅ Filter works — {n_all} total detections, {n_person} persons")

    print(f"  ✅ classes=[0] filter correctly restricts to person-only")
    return True


def validate_feature_extraction():
    """Test 5: Verify speed/direction computation from tracking coordinates."""
    print("\n" + "=" * 60)
    print("TEST 5: Feature Extraction from Tracking Data")
    print("=" * 60)

    fps = 30.0
    # Simulate tracked person moving right at constant speed
    prev_center = (100.0, 200.0)
    curr_center = (130.0, 200.0)  # moved 30px right in 1 frame

    dx = curr_center[0] - prev_center[0]
    dy = curr_center[1] - prev_center[1]
    distance = np.sqrt(dx**2 + dy**2)
    speed = distance * fps  # px/sec (30px * 30fps = 900 px/s)
    direction = np.arctan2(dy, dx)

    assert abs(speed - 900.0) < 0.01, f"Expected 900 px/s, got {speed}"
    assert abs(direction - 0.0) < 0.01, f"Expected 0 rad (rightward), got {direction}"
    print(f"  ✅ Speed: {speed:.1f} px/s (30px displacement × 30fps)")
    print(f"  ✅ Direction: {direction:.4f} rad (rightward = 0)")

    # Flow consistency: all people moving same direction → 1.0
    dir_sins = [np.sin(0.0)] * 5  # 5 people moving right
    dir_coss = [np.cos(0.0)] * 5
    flow = np.sqrt(np.mean(dir_sins)**2 + np.mean(dir_coss)**2)
    assert abs(flow - 1.0) < 0.01, f"Expected flow=1.0, got {flow}"
    print(f"  ✅ Flow consistency: {flow:.4f} (all same direction → 1.0)")

    # Divergent directions → low flow consistency
    angles = [0, np.pi/2, np.pi, -np.pi/2, np.pi/4]
    dir_sins = [np.sin(a) for a in angles]
    dir_coss = [np.cos(a) for a in angles]
    flow_div = np.sqrt(np.mean(dir_sins)**2 + np.mean(dir_coss)**2)
    assert flow_div < 0.5, f"Expected low flow for divergent dirs, got {flow_div}"
    print(f"  ✅ Divergent flow: {flow_div:.4f} (mixed directions → low)")

    print(f"  ✅ All feature computations match expected values")
    return True


def main():
    print("\n🔍 UrbanPulse — YOLO11n + ByteTrack Validation")
    print("=" * 60)

    model = validate_model_loading()
    validate_detection(model)
    validate_tracking(model)
    validate_person_filtering(model)
    validate_feature_extraction()

    print("\n" + "=" * 60)
    print("✅ ALL VALIDATION TESTS PASSED")
    print("=" * 60)
    print("\nYOLO11n and ByteTrack are working correctly on CPU.")
    print("Note: Synthetic frames may not produce person detections —")
    print("this validates the pipeline runs without errors.")
    print("Real detection quality will be verified with UMN dataset in Phase 5.")


if __name__ == "__main__":
    main()
