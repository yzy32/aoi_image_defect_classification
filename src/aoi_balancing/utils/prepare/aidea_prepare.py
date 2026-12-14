"""Validate local AIdea data and freeze a stratified real-only split."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from ...class_names import AIDEA_CLASSES


def load_labels(data_dir):
    data_dir = Path(data_dir)
    frame = pd.read_csv(data_dir / "train.csv")
    if set(frame.columns) != {"ID", "Label"}:
        raise ValueError("Expected ID,Label columns in train.csv")
    if frame.empty or frame.isna().any().any() or frame.ID.duplicated().any():
        raise ValueError("Labels must be nonempty, complete, and have unique IDs")
    if not frame.Label.isin(range(6)).all() or set(frame.Label) != set(range(6)):
        raise ValueError("Expected all six integer labels 0..5")
    frame["Label"] = frame.Label.astype(int)
    for name in frame.ID:
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Invalid image ID: {name}")
        if not (data_dir / "train_images" / name).is_file():
            raise FileNotFoundError(name)
    return frame.sort_values("ID").reset_index(drop=True)


def audit(data_dir):
    """Decode every labeled image; identify exact byte duplicates before splitting."""
    data_dir = Path(data_dir)
    frame = load_labels(data_dir)
    hashes, layouts = {}, {}
    for name in frame.ID:
        path = data_dir / "train_images" / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes.setdefault(digest, []).append(name)
        with Image.open(path) as image:
            image.load()
            key = f"{image.width}x{image.height}:{image.mode}"
            layouts[key] = layouts.get(key, 0) + 1
    return {
        "source": str(data_dir / "train.csv"), "labeled_images": len(frame),
        "class_counts": {AIDEA_CLASSES[i]: int((frame.Label == i).sum()) for i in range(6)},
        "image_layouts": layouts,
        "exact_duplicate_groups": [names for names in hashes.values() if len(names) > 1],
        "note": "Byte hashes do not detect re-encoded or near-duplicate images; review these before training.",
    }


def split_data(data_dir, output_dir, seed=42):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite frozen splits: {output_dir}")
    frame = load_labels(data_dir)
    train, holdout = train_test_split(frame, test_size=0.4, stratify=frame.Label, random_state=seed)
    val, test = train_test_split(holdout, test_size=0.5, stratify=holdout.Label, random_state=seed)
    # Fingerprint names, labels, and actual image bytes so a split can be audited later.
    fingerprint = hashlib.sha256((data_dir / "train.csv").read_bytes())
    for name in frame.ID:
        fingerprint.update(name.encode())
        fingerprint.update(hashlib.sha256((data_dir / "train_images" / name).read_bytes()).digest())
    output_dir.mkdir(parents=True)
    counts = {}
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.sort_values("ID").to_csv(output_dir / f"{name}.csv", index=False)
        counts[name] = {str(i): int((part.Label == i).sum()) for i in range(6)}
    metadata = {"label_mapping": {str(i): name for i, name in enumerate(AIDEA_CLASSES)},
                "seed": seed, "fractions": [0.6, 0.2, 0.2],
                "dataset_sha256": fingerprint.hexdigest(), "class_counts": counts,
                "exact_duplicate_policy": "independent stratified split; duplicates not checked",
                "sklearn_version": __import__("sklearn").__version__}
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def balancing_plan(train):
    """Fill 50%/100% of each defect gap; round partial additions up deterministically."""
    counts = train.Label.value_counts().reindex(range(6), fill_value=0)
    if (counts == 0).any():
        raise ValueError("Training split must contain all six classes")
    largest = int(counts.max())
    rows = []
    for label, count in counts.items():
        gap = 0 if label == 0 else largest - int(count)
        rows.append({"Label": label, "class": AIDEA_CLASSES[label], "real": int(count),
                     "partial_add": (gap + 1) // 2, "complete_add": gap,
                     "partial_total": int(count) + (gap + 1) // 2,
                     "complete_total": int(count) + gap})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "split", "plan"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.action == "audit":
        print(json.dumps(audit(args.data_dir), indent=2))
    elif args.action == "split":
        print(json.dumps(split_data(args.data_dir, args.split_dir, args.seed), indent=2))
    else:
        print(balancing_plan(pd.read_csv(args.split_dir / "train.csv")).to_string(index=False))


if __name__ == "__main__":
    main()
