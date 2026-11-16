"""End-to-end LSTM training, validation threshold tuning, and held-out test evaluation.

Runs on real features extracted from the UMN dataset.
Saves model artifacts to models/ for inference and dashboard analytics.

Usage:
    python scripts/train_and_evaluate.py
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import annotations, evaluate, sequences, train


def run_pipeline(
    features_csv: str = "data/umn_crowd_features.csv",
    output_dir: str = "models",
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 8,
):
    print("=" * 65)
    print("URBANPULSE — LSTM TRAINING & EVALUATION PIPELINE")
    print("=" * 65)

    if not os.path.exists(features_csv):
        raise FileNotFoundError(f"Feature dataset not found: {features_csv}")

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(features_csv)
    print(f"Loaded feature dataset: {len(df)} frames from {features_csv}")

    # Prepare leakage-safe sequences
    print("\nPreparing leakage-safe sequences...")
    splits = sequences.prepare_splits(df)

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    print(f"  Train:      {X_train.shape} | Labels [Normal, Abnormal]: {np.bincount(y_train, minlength=2)}")
    print(f"  Validation: {X_val.shape}   | Labels [Normal, Abnormal]: {np.bincount(y_val, minlength=2)}")
    print(f"  Test:       {X_test.shape}  | Labels [Normal, Abnormal]: {np.bincount(y_test, minlength=2)}")

    # Train model
    print("\nTraining LSTM binary sequence classifier...")
    train_result = train.train(
        splits,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
    )
    model = train_result["model"]

    # Select optimal decision threshold on VALIDATION set
    print("\nTuning decision threshold on validation set (PR curve F1-max)...")
    threshold_info = evaluate.select_threshold(model, X_val, y_val)
    best_threshold = threshold_info["threshold"]

    # Evaluate on held-out TEST set
    print("\nEvaluating on held-out test set with frozen threshold...")
    test_info = evaluate.evaluate_test(
        model=model,
        X_test=X_test,
        y_test=y_test,
        threshold=best_threshold,
        meta_test=splits["meta_test"],
    )

    # Print complete evaluation report
    evaluate.print_report(threshold_info, test_info)

    # Update config with chosen threshold
    config_path = os.path.join(output_dir, "urbanpulse_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    config["probability_threshold"] = round(best_threshold, 4)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Save real test evaluation metrics for the dashboard
    metrics_path = os.path.join(output_dir, "urbanpulse_eval_metrics.json")
    eval_metrics = {
        "threshold": round(best_threshold, 4),
        "val_precision": round(threshold_info["val_precision"], 4),
        "val_recall": round(threshold_info["val_recall"], 4),
        "val_f1": round(threshold_info["val_f1"], 4),
        "confusion_matrix": test_info["confusion_matrix"],
        "classification_report": test_info["classification_report"],
        "per_clip_cm": test_info["per_clip_cm"],
        "pr_auc": round(test_info.get("pr_auc", 0.0), 4),
        "roc_auc": round(test_info.get("roc_auc", 0.0), 4),
    }
    with open(metrics_path, "w") as f:
        json.dump(eval_metrics, f, indent=2)

    print("\n" + "=" * 65)
    print("SAVED MODEL ARTIFACTS")
    print("=" * 65)
    for fname in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, fname)
        if os.path.isfile(fpath):
            print(f"  {fname:35s} ({os.path.getsize(fpath):,} bytes)")

    return {
        "model": model,
        "threshold_info": threshold_info,
        "test_info": test_info,
        "eval_metrics": eval_metrics,
    }


if __name__ == "__main__":
    feat_path = Path(__file__).resolve().parent.parent / "data" / "umn_crowd_features.csv"
    out_dir = Path(__file__).resolve().parent.parent / "models"
    run_pipeline(features_csv=str(feat_path), output_dir=str(out_dir))
