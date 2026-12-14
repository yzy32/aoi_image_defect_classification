"""Evaluate ID-aligned predictions against a frozen, real-only manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from .class_names import DATASET_CLASSES


def evaluate_predictions(manifest, predictions, class_names):
    if len(class_names) != 6 or len(set(class_names)) != 6:
        raise ValueError("Exactly six unique class names are required")
    if set(manifest.columns) != {"ID", "Label"} or set(predictions.columns) != {"ID", "prediction"}:
        raise ValueError("Expected manifest ID,Label and predictions ID,prediction")
    for frame in (manifest, predictions):
        if frame.empty or frame.isna().any().any() or frame.ID.duplicated().any():
            raise ValueError("Rows must be nonempty, complete, and unique by ID")
    if set(manifest.ID) != set(predictions.ID):
        raise ValueError("Prediction IDs must match the entire manifest exactly")
    if not manifest.Label.isin(range(6)).all() or not predictions.prediction.isin(range(6)).all():
        raise ValueError("Labels and predictions must be integers 0..5")
    aligned = manifest.merge(predictions, on="ID", validate="one_to_one")
    y, pred = aligned.Label.to_numpy(), aligned.prediction.to_numpy()
    recalls = recall_score(y, pred, labels=list(range(6)), average=None, zero_division=0)
    normal = y == 0
    if set(y) != set(range(6)):
        raise ValueError("Evaluation manifest must contain all six classes")
    return {
        "n": len(y), "macro_f1": float(f1_score(y, pred, labels=list(range(6)), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class_recall": dict(zip(class_names, recalls.tolist())),
        "detection_recall": float(np.mean(pred[~normal] != 0)),
        "normal_false_alarm_rate": float(np.mean(pred[normal] != 0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
        "class_names": list(class_names),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aidea", "magnetic"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate_predictions(pd.read_csv(args.manifest), pd.read_csv(args.predictions), DATASET_CLASSES[args.dataset])
    result["sources"] = {"manifest": str(args.manifest), "predictions": str(args.predictions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
