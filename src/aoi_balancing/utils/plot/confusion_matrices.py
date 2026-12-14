"""Plot verified confusion matrices from one evaluation directory."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def read_labels(path, field):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["ID"]: int(row[field]) for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return result


def verified_matrix(metrics_path):
    metrics = json.loads(metrics_path.read_text())
    truth = read_labels(Path(metrics["sources"]["manifest"]), "Label")
    predictions = read_labels(Path(metrics["sources"]["predictions"]), "prediction")
    if truth.keys() != predictions.keys():
        raise ValueError(f"Mismatched prediction IDs in {metrics_path}")
    matrix = np.zeros((6, 6), dtype=int)
    for image_id, label in truth.items():
        matrix[label, predictions[image_id]] += 1
    if matrix.tolist() != metrics["confusion_matrix"]:
        raise ValueError(f"Saved confusion matrix differs from predictions: {metrics_path}")
    return matrix


def plot_group(output, dataset, seed, labels, group, entries, matrices):
    columns = min(5, len(entries))
    rows = (len(entries) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.6 * columns, 4.6 * rows), layout="constrained", squeeze=False)
    for axis, matrix, (key, title) in zip(axes.flat, matrices, entries):
        counts = matrix.sum(axis=1, keepdims=True)
        proportions = np.divide(matrix, counts, out=np.zeros_like(matrix, dtype=float), where=counts != 0)
        im = axis.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
        axis.set_xticks(range(6), labels, rotation=40, ha="right")
        axis.set_yticks(range(6), labels)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(f"{key.replace('_', ' / ')}: {title}")
        for row in range(6):
            for col in range(6):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                          color="white" if proportions[row, col] > 0.55 else "black", fontsize=9)
    for axis in axes.flat[len(entries):]:
        axis.set_visible(False)
    fig.colorbar(im, ax=axes, label="Proportion within true class", shrink=0.82)
    fig.suptitle(f"{dataset} Test Data: seed {seed}\nCell labels: image counts; color: row-normalized proportion", fontsize=14)
    stem = f"{dataset.lower().replace(' ', '_')}_{group}_seed{seed}"
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--evaluation-dir", type=Path, required=True, help="Directory containing evaluation_plan.json and test results")
    parser.add_argument("--combined", action="store_true", help="Put all evaluated conditions in one figure")
    args = parser.parse_args()
    controls = [("A", "Real only"), ("B", "Class-weighted"), ("C1", "Repeated real, partial"),
                ("C2", "Repeated real, complete")]
    generated = [(f"D{level}_{size}", f"DCGAN {size} px, {'partial' if level == 1 else 'complete'}")
                 for level in (1, 2) for size in (64, 128, 256)]
    plan = json.loads((args.evaluation_dir / "evaluation_plan.json").read_text())
    names = [item["condition"] for item in plan["runs"]]
    known = dict(controls + generated)
    if not names or len(names) != len(set(names)) or not set(names).issubset(known):
        raise ValueError("Evaluation plan must list unique, recognized conditions")
    dataset = {"aidea": "AIdea", "magnetic": "Magnetic Tile"}.get(plan["dataset"])
    if dataset is None:
        raise ValueError(f"Unrecognized dataset: {plan['dataset']}")
    matrices, labels = {}, None
    for name in names:
        path = args.evaluation_dir / name / "test_metrics.json"
        metrics = json.loads(path.read_text())
        current_labels = metrics["class_names"]
        if len(current_labels) != 6 or (labels is not None and current_labels != labels):
            raise ValueError(f"Inconsistent class names: {path}")
        labels = current_labels
        matrices[name] = verified_matrix(path)
    args.output.mkdir(parents=True, exist_ok=False)
    groups = [("all_conditions", controls + generated)] if args.combined else [("controls", controls), ("dcgan", generated)]
    for group, choices in groups:
        entries = [entry for entry in choices if entry[0] in matrices]
        if entries:
            plot_group(args.output, dataset, plan["seed"], labels, group, entries,
                       [matrices[name] for name, _ in entries])
    print(f"Verified and plotted {dataset}, seed {plan['seed']}: {len(names)} conditions", flush=True)


if __name__ == "__main__":
    main()
