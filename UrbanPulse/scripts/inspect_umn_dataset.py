"""Inspect UMN dataset video, verify clip boundaries, scenes, and visual features.

Run: python scripts/inspect_umn_dataset.py
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import annotations


def inspect_video(video_path: str):
    """Verify video properties, scene cuts, and annotation alignment."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=" * 65)
    print("UMN DATASET VIDEO PROPERTIES")
    print("=" * 65)
    print(f"  Path:         {video_path}")
    print(f"  File size:    {os.path.getsize(video_path) / 1024 / 1024:.2f} MB")
    print(f"  Total frames: {total_frames}")
    print(f"  FPS:          {fps}")
    print(f"  Resolution:   {w} x {h}")
    print(f"  Duration:     {total_frames / fps:.2f} seconds ({total_frames / fps / 60:.2f} minutes)")

    assert total_frames == annotations.TOTAL_FRAMES, (
        f"Frame count mismatch: {total_frames} vs {annotations.TOTAL_FRAMES}"
    )

    df_ann = annotations.get_annotations()
    print("\n" + "=" * 65)
    print("CLIP BOUNDARIES & ONSET INSPECTION")
    print("=" * 65)

    summary = []
    for _, row in df_ann.iterrows():
        cid = int(row["clip_id"])
        start = int(row["start_frame"])
        end = int(row["end_frame"])
        scene = row["scene"]
        onset = row["abnormal_onset_frame"]
        conf = row["confidence"]

        # Read sample normal frame (midway between start and onset)
        normal_idx = (start + int(onset)) // 2 if pd.notna(onset) else (start + end) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, normal_idx)
        ret1, frame_norm = cap.read()

        # Read sample abnormal frame if resolved
        ret2, frame_abnorm = False, None
        if pd.notna(onset):
            abnorm_idx = min(int(onset) + 15, end)
            cap.set(cv2.CAP_PROP_POS_FRAMES, abnorm_idx)
            ret2, frame_abnorm = cap.read()

        summary.append({
            "Clip": cid,
            "Scene": scene,
            "Frames": f"{start} - {end} ({end - start + 1}f)",
            "Duration": f"{(end - start + 1) / fps:.1f}s",
            "Onset Frame": int(onset) if pd.notna(onset) else "Unresolved",
            "Confidence": conf,
            "Normal Frame Mean": f"{frame_norm.mean():.1f}" if ret1 else "Error",
            "Abnormal Frame Mean": f"{frame_abnorm.mean():.1f}" if ret2 else "N/A",
        })

    cap.release()

    df_summary = pd.DataFrame(summary)
    print(df_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("SPLIT DATA DISTRIBUTION (LEAKAGE-SAFE)")
    print("=" * 65)
    from src import sequences
    clip_ids = annotations.assign_clip_ids()
    labels = annotations.build_frame_labels(exclude_unresolved=True)

    for split_name, clips in [
        ("Train", sequences.DEFAULT_TRAIN_CLIPS),
        ("Validation", sequences.DEFAULT_VAL_CLIPS),
        ("Test", sequences.DEFAULT_TEST_CLIPS),
    ]:
        mask = np.isin(clip_ids, clips)
        split_labels = labels[mask]
        valid_labels = split_labels[split_labels >= 0]
        normal_count = (valid_labels == 0).sum()
        abnormal_count = (valid_labels == 1).sum()
        excluded_count = (split_labels == -1).sum()

        print(f"  {split_name:10s} (Clips {str(clips):16s}): "
              f"Total={mask.sum()}f | Normal={normal_count}f | "
              f"Abnormal={abnormal_count}f | Masked={excluded_count}f")

    print("\n✅ Dataset inspection completed successfully.")


if __name__ == "__main__":
    v_path = Path(__file__).resolve().parent.parent / "data" / "umn_crowd.avi"
    inspect_video(str(v_path))
