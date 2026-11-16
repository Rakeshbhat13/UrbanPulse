"""Batch crowd movement feature extraction on the UMN dataset video.

Extracts raw person tracks using YOLO11n + ByteTrack, computes movement
vectors, aggregates crowd statistics, and merges ground truth annotations.

Usage:
    python scripts/extract_features.py [--limit N] [--checkpoint-every N]

Options:
    --limit N             Process only the first N frames (useful for testing).
    --checkpoint-every N  Save intermediate CSV every N frames [default: 1000].
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import annotations, video_features


def extract_features(
    video_path: str,
    output_csv: str = "data/umn_crowd_features.csv",
    raw_csv: str = "data/umn_raw_detections.csv",
    limit: int | None = None,
    checkpoint_every: int = 1000,
):
    """Run full extraction pipeline over video and save features."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Resolve model path
    model_path = Path(__file__).resolve().parent.parent / "yolo11n.pt"
    model = YOLO(str(model_path) if model_path.exists() else "yolo11n.pt")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    process_frames = min(total_frames, limit) if limit else total_frames

    print("=" * 65)
    print("STARTING BATCH FEATURE EXTRACTION")
    print("=" * 65)
    print(f"  Input video:     {video_path}")
    print(f"  Total frames:    {total_frames} (processing: {process_frames})")
    print(f"  FPS:             {fps}")
    print(f"  Output features: {output_csv}")
    print(f"  Raw detections:  {raw_csv}")
    print("=" * 65)

    raw_records = []
    frame_idx = 0
    t0 = time.time()

    clip_mapping = annotations.assign_clip_ids(total_frames)

    while frame_idx < process_frames:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            classes=[0],
            conf=0.3,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            ids = boxes.id.cpu().numpy().flatten().astype(int)
            coords = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy().flatten()

            for pid, (x1, y1, x2, y2), conf in zip(ids, coords, confs):
                if pid >= 0:
                    raw_records.append({
                        "frame": frame_idx,
                        "person_id": pid,
                        "center_x": float((x1 + x2) / 2.0),
                        "center_y": float((y1 + y2) / 2.0),
                        "confidence": float(conf),
                        "clip_id": int(clip_mapping[frame_idx]),
                    })

        frame_idx += 1

        if frame_idx % 250 == 0 or frame_idx == process_frames:
            elapsed = time.time() - t0
            curr_fps = frame_idx / elapsed
            eta_sec = (process_frames - frame_idx) / curr_fps if curr_fps > 0 else 0
            print(f"  Frame {frame_idx:4d}/{process_frames} | "
                  f"Detections: {len(raw_records):6d} | "
                  f"Speed: {curr_fps:4.1f} FPS | "
                  f"ETA: {eta_sec/60:4.1f} min")

        # Periodic checkpoint of raw detections
        if checkpoint_every and frame_idx % checkpoint_every == 0 and raw_records:
            os.makedirs(os.path.dirname(raw_csv) or ".", exist_ok=True)
            pd.DataFrame(raw_records).to_csv(raw_csv, index=False)

    cap.release()
    total_time = time.time() - t0
    print(f"\n✅ Video tracking complete in {total_time:.1f}s ({process_frames/total_time:.1f} FPS).")

    # Save final raw detections
    os.makedirs(os.path.dirname(raw_csv) or ".", exist_ok=True)
    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(raw_csv, index=False)
    print(f"  Saved raw detections: {len(df_raw)} records -> {raw_csv}")

    # Compute movement vectors and frame aggregates
    print("Computing movement velocities and crowd statistics...")
    if not df_raw.empty:
        movement_df = video_features.compute_person_movement(df_raw, fps=fps)
        features = video_features.aggregate_frame_features(movement_df)
    else:
        features = pd.DataFrame(columns=["frame"] + video_features.FEATURE_COLUMNS)

    # Reindex to guarantee all frames are present
    features = video_features.reindex_to_all_frames(features, total_frames=process_frames)
    features = video_features.add_count_features(features)

    # Attach ground-truth annotations and clip metadata
    features["clip_id"] = clip_mapping[:process_frames]
    labels = annotations.build_frame_labels(process_frames, exclude_unresolved=True)
    features["label"] = labels

    # Save final features dataset
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    features.to_csv(output_csv, index=False)
    print(f"  Saved crowd features: {len(features)} frames -> {output_csv}")
    print("\nSample features head:")
    print(features[["frame", "clip_id", "person_count", "avg_speed", "flow_consistency", "label"]].head())

    return features


def main():
    parser = argparse.ArgumentParser(description="Extract crowd features from UMN video.")
    parser.add_argument("--limit", type=int, default=None, help="Process first N frames.")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Checkpoint frequency.")
    parser.add_argument("--video", type=str, default=None, help="Custom video path.")
    parser.add_argument("--output", type=str, default="data/umn_crowd_features.csv", help="Output CSV path.")
    args = parser.parse_args()

    v_path = args.video or str(Path(__file__).resolve().parent.parent / "data" / "umn_crowd.avi")
    extract_features(
        video_path=v_path,
        output_csv=args.output,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
