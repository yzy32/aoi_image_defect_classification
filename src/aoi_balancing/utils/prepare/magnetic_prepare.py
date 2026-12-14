"""Create a separate JPEG copy and frozen real-only Magnetic Tile split."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import sklearn
from PIL import Image
from sklearn.model_selection import train_test_split

from ...class_names import MAGNETIC_CLASSES as CLASSES


def inspect_dataset(root):
    """Inventory source images and identify exact duplicates before splitting."""
    root = Path(root)
    entries, byte_groups, pixel_groups = [], defaultdict(list), defaultdict(list)
    layouts, counts, missing_masks = Counter(), {}, []
    fingerprint = hashlib.sha256()
    for label, name in enumerate(CLASSES):
        folder = root / f"MT_{name}" / "Imgs"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing dataset folder: {folder}")
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
        if not images:
            raise ValueError(f"No JPEG images found in {folder}")
        counts[name] = len(images)
        for path in images:
            relative = path.relative_to(root).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                image.load()
                layouts[f"{image.width}x{image.height}:{image.mode}"] += 1
                gray = image.convert("L")
                pixel_hash = hashlib.sha256(f"{gray.width}x{gray.height}:L\0".encode() + gray.tobytes()).hexdigest()
            if not path.with_suffix(".png").is_file():
                missing_masks.append(relative)
            record = {"path": relative, "label": label, "class": name}
            entries.append(record)
            byte_groups[digest].append(record)
            pixel_groups[pixel_hash].append(record)
            fingerprint.update(f"{relative}\0{label}\0{digest}\n".encode())

    def duplicates(groups):
        return [items for items in groups.values() if len(items) > 1]

    return {
        "dataset": "Magnetic Tile", "root": str(root),
        "label_mapping": {str(i): name for i, name in enumerate(CLASSES)},
        "source_image_count": len(entries), "class_counts": counts,
        "image_layouts": dict(sorted(layouts.items())),
        "source_images_fingerprint_sha256": fingerprint.hexdigest(),
        "exact_byte_duplicate_groups": duplicates(byte_groups),
        "exact_grayscale_pixel_duplicate_groups": duplicates(pixel_groups),
        "images_without_same_stem_png_mask": missing_masks,
        "notes": ["Only JPEG source images are counted; PNG masks are excluded.",
                  "The grayscale pixel check does not detect near duplicates or shared acquisition groups.",
                  "Mask existence is reported but mask content and source labels are not validated."],
    }


def prepare(root, destination, split, seed=42):
    root, destination, split = Path(root), Path(destination), Path(split)
    if destination.exists() or split.exists():
        raise FileExistsError("Refusing to overwrite an existing dataset or frozen split")
    audit = inspect_dataset(root)
    if audit["exact_byte_duplicate_groups"] or audit["exact_grayscale_pixel_duplicate_groups"]:
        raise ValueError("Exact duplicates require an explicit split policy before preparation")
    records, mapping = [], []
    for label, name in enumerate(CLASSES):
        folder = root / f"MT_{name}" / "Imgs"
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
        for path in images:
            image_id = f"{name}__{path.name}"
            records.append({"ID": image_id, "Label": label})
            mapping.append({"ID": image_id, "Label": label, "source": path.relative_to(root).as_posix()})
    frame = pd.DataFrame(records).sort_values("ID").reset_index(drop=True)
    if frame.ID.duplicated().any():
        raise ValueError("Prepared image IDs are not unique")
    train, holdout = train_test_split(frame, test_size=0.4, stratify=frame.Label, random_state=seed)
    val, test = train_test_split(holdout, test_size=0.5, stratify=holdout.Label, random_state=seed)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "train_images").mkdir()
    for row in mapping:
        shutil.copyfile(root / row["source"], destination / "train_images" / row["ID"])
    frame.to_csv(destination / "train.csv", index=False)
    with (destination / "source_mapping.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["ID", "Label", "source"])
        writer.writeheader()
        writer.writerows(mapping)
    split.mkdir(parents=True, exist_ok=False)
    counts = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.sort_values("ID").to_csv(split / f"{name}.csv", index=False)
        counts[name] = {CLASSES[i]: int((part.Label == i).sum()) for i in range(6)}
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    metadata = {"dataset": "Magnetic Tile", "source_root": str(root), "source_git_revision": revision.stdout.strip() or None,
                "source_images_fingerprint_sha256": audit["source_images_fingerprint_sha256"],
                "dataset_sha256": audit["source_images_fingerprint_sha256"],
                "label_mapping": audit["label_mapping"], "seed": seed, "fractions": [0.6, 0.2, 0.2],
                "split_method": "two stratified random splits", "class_counts": counts,
                "exact_duplicate_policy": "reject byte or grayscale pixel duplicates",
                "sklearn_version": sklearn.__version__, "audit": audit}
    (split / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"data_dir": str(destination), "split_dir": str(split), "class_counts": counts,
            "source_images_fingerprint_sha256": metadata["source_images_fingerprint_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit", action="store_true", help="Only inspect the source dataset")
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(inspect_dataset(args.root), indent=2))
        return
    if args.data_dir is None or args.split_dir is None:
        parser.error("--data-dir and --split-dir are required unless --audit is specified")
    print(json.dumps(prepare(args.root, args.data_dir, args.split_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
