"""Train a D1/D2 classifier from a fixed, traceable generated-image pool."""
import argparse
import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path
from PIL import Image

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from .utils.classifier.classifier import AOIDataset, make_model, sha256, sync, validate


class MixedTrainDataset(AOIDataset):
    def __init__(self, manifest, images, pool, condition, split_dir, dataset):
        super().__init__(manifest, images, 256, True, dataset)
        pool = pool.resolve()
        config = json.loads((pool / "config.json").read_text())
        timing = json.loads((pool / "timing.json").read_text())
        if config.get("status") != "resolution pilot generation" or config.get("checkpoint_epoch") != 100 or config.get("manual_curation") is not False:
            raise ValueError("Invalid or manually curated generated pool")
        if config["train_manifest_sha256"] != sha256(manifest) or config["split_metadata_sha256"] != sha256(split_dir / "metadata.json"):
            raise ValueError("Generated pool does not match the frozen split")
        selected = pd.read_csv(pool / f"{condition}_generated.csv")
        full = pd.read_csv(pool / "D2_generated.csv")
        if len(selected) != timing[f"{condition.lower()}_images"] or len(full) != timing["d2_images"]:
            raise ValueError("Generated pool completion record does not match its manifests")
        required = {"ID", "Label", "path", "noise_seed", "noise_index", "image_sha256", "checkpoint_sha256"}
        if set(selected.columns) != required or selected.isna().any().any() or selected.ID.duplicated().any():
            raise ValueError("Invalid generated manifest")
        if set(full.columns) != required or full.ID.duplicated().any():
            raise ValueError("Invalid D2 manifest")
        if not set(selected.ID).issubset(set(full.ID)):
            raise ValueError("D1 must be a subset of D2")
        if not selected.merge(full, on=list(required), how="left", indicator=True)["_merge"].eq("both").all():
            raise ValueError("D1 rows do not match the corresponding D2 rows")
        counts = self.frame.Label.value_counts().reindex(range(6), fill_value=0)
        largest = int(counts.max())
        expected = {label: ((largest - int(counts[label]) + 1) // 2 if condition == "D1"
                            else largest - int(counts[label])) for label in range(1, 6)}
        actual = selected.Label.value_counts().to_dict()
        if any(actual.get(label, 0) != amount for label, amount in expected.items()) or not set(actual).issubset(expected):
            raise ValueError("Generated class counts do not match balancing targets")
        paths = []
        for row in selected.itertuples(index=False):
            path = (pool / row.path).resolve()
            if not path.is_relative_to(pool / "images") or path.name != row.ID:
                raise ValueError("Invalid generated image path")
            if sha256(path) != row.image_sha256:
                raise ValueError(f"Generated image hash mismatch: {path}")
            if config["sources"][str(row.Label)]["sha256"] != row.checkpoint_sha256:
                raise ValueError("Generated checkpoint provenance mismatch")
            paths.append(str(path))
        if set(selected.ID) & set(self.frame.ID):
            raise ValueError("Generated and real image IDs overlap")
        real = self.frame.assign(source="real", path=self.frame.ID.map(lambda x: str(images / x)))
        synthetic = selected[["ID", "Label"]].assign(source="generated", path=paths)
        self.frame = pd.concat([real, synthetic], ignore_index=True)
        self.pool_config = config

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.path) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, int(row.Label), row.ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aidea", "magnetic"), required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=("D1", "D2"), required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Classifier training seed; must match condition A")
    parser.add_argument("--initial-run", type=Path, default=Path("outputs/runs/formal_a_resnet18_256_seed42"),
                        help="Completed condition A run containing the initial state and provenance")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process; use an MPS-enabled terminal or select another device")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not (args.split_dir / "metadata.json").is_file():
        raise FileNotFoundError("Frozen split metadata is required")
    device = torch.device(args.device)
    real_train = AOIDataset(args.split_dir / "train.csv", args.data_dir / "train_images", 256, True, args.dataset)
    train = MixedTrainDataset(args.split_dir / "train.csv", args.data_dir / "train_images", args.pool, args.condition, args.split_dir, args.dataset)
    val = AOIDataset(args.split_dir / "val.csv", args.data_dir / "train_images", 256, False, args.dataset)
    if set(train.frame.ID) & set(val.frame.ID):
        raise ValueError("Train and validation IDs overlap")
    initial_path = args.initial_run / "initial_state.pt"
    initial_provenance = json.loads((args.initial_run / "provenance.json").read_text())
    initial_config = json.loads((args.initial_run / "config.json").read_text())
    if initial_config.get("condition") != "A":
        raise ValueError("Initial run must be condition A")
    expected = {"architecture": "resnet18", "weights": "IMAGENET1K_V1", "size": 256,
                "batch_size": 16, "seed": args.seed, "optimizer": "Adam", "learning_rate": 0.001,
                "max_updates": 2850, "check_interval_updates": 95, "lr_patience_checks": 10,
                "lr_factor": 0.1, "early_stopping": False,
                "flip_probabilities": {"horizontal": 0.5, "vertical": 0.5}}
    if any(initial_config.get(key) != value for key, value in expected.items()):
        raise ValueError("Condition A configuration does not match the D comparison settings")
    for key, path in (("initial_state_sha256", initial_path),
                      ("split_metadata_sha256", args.split_dir / "metadata.json"),
                      ("train_manifest_sha256", args.split_dir / "train.csv"),
                      ("validation_manifest_sha256", args.split_dir / "val.csv")):
        if initial_provenance.get(key) != sha256(path):
            raise ValueError(f"Condition A provenance mismatch: {key}")
    counts = [int((real_train.frame.Label == label).sum()) for label in range(6)]
    combined_counts = [int((train.frame.Label == label).sum()) for label in range(6)]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "mps":
        torch.mps.manual_seed(args.seed)
    model = make_model("resnet18")
    model.load_state_dict(torch.load(initial_path, map_location="cpu", weights_only=True), strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    train.frame.to_csv(args.output / "train_manifest.csv", index=False)
    config = {"condition": args.condition, "architecture": "resnet18", "weights": "IMAGENET1K_V1",
              "size": 256, "batch_size": 16, "seed": args.seed, "optimizer": "Adam",
              "learning_rate": 0.001, "loss": "unweighted cross entropy", "max_updates": 2850,
              "real_class_counts": counts, "training_class_counts": combined_counts,
              "generated_pool": str(args.pool), "generated_size": train.pool_config["size"],
              "generated_manifest": str(args.pool / f"{args.condition}_generated.csv"),
              "initial_run": str(args.initial_run),
              "check_interval_updates": 95, "lr_patience_checks": 10, "lr_factor": 0.1,
              "lr_monitor": "sample-weighted mean training loss in each 95-update block",
              "checkpoint_selection": "validation macro-F1, earliest on ties", "early_stopping": False,
              "device": args.device, "split_dir": str(args.split_dir), "data_dir": str(args.data_dir),
              "flip_probabilities": {"horizontal": 0.5, "vertical": 0.5}}
    if train.pool_config.get("pool_variant"):
        config["pool_variant"] = train.pool_config["pool_variant"]
        config["evaluation_note"] = "Exploratory extension after existing validation and test results were observed."
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    environment = {"platform": platform.platform(), "python": platform.python_version(),
                   "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                   "device": args.device}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    provenance = {"git_revision": revision.stdout.strip() or None,
                  "note": "Working tree may contain uncommitted changes; see recorded source hashes.",
                  "runner_sha256": sha256(Path(__file__)),
                  "classifier_source_sha256": sha256(Path(__file__).parent / "utils" / "classifier" / "classifier.py"),
                  "evaluation_source_sha256": sha256(Path(__file__).with_name("evaluation.py")),
                  "split_metadata_sha256": sha256(args.split_dir / "metadata.json"),
                  "train_manifest_sha256": sha256(args.split_dir / "train.csv"),
                  "condition_train_manifest_sha256": sha256(args.output / "train_manifest.csv"),
                  "generated_manifest_sha256": sha256(args.pool / f"{args.condition}_generated.csv"),
                  "generated_pool_config_sha256": sha256(args.pool / "config.json"),
                  "validation_manifest_sha256": sha256(args.split_dir / "val.csv"),
                  "initial_state_sha256": sha256(initial_path),
                  "initial_state_source": str(initial_path)}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    model.to(device)
    train_loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=16, shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_score, best_loss, bad_checks = -1.0, float("inf"), 0
    step, epoch, examples, block_samples, block_sum = 0, 0, 0, 0, 0.0
    exposures = [0] * 6
    sync(device)
    started = time.perf_counter()
    with (args.output / "history.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "examples_seen", "train_loss", "val_loss", "val_macro_f1",
                         "learning_rate", "next_learning_rate", "elapsed_seconds"])
        while step < 2850:
            epoch += 1
            model.train()
            for images, labels, _ in train_loader:
                for label in labels.tolist():
                    exposures[label] += 1
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                batch_size = len(labels)
                block_sum += loss.item() * batch_size
                block_samples += batch_size
                examples += batch_size
                step += 1
                if step % 95 == 0:
                    block_loss = block_sum / block_samples
                    lr = optimizer.param_groups[0]["lr"]
                    predictions, metrics, val_loss = validate(model, val_loader, device, val.frame)
                    if metrics["macro_f1"] > best_score:
                        best_score = metrics["macro_f1"]
                        torch.save({"model": model.state_dict(), "epoch": epoch, "step": step}, args.output / "best_checkpoint.pt")
                        predictions.to_csv(args.output / "val_predictions.csv", index=False)
                        metrics["sources"] = {"manifest": str(args.split_dir / "val.csv"),
                                              "predictions": str(args.output / "val_predictions.csv")}
                        (args.output / "val_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                    if block_loss < best_loss:
                        best_loss, bad_checks = block_loss, 0
                    else:
                        bad_checks += 1
                        if bad_checks >= 10:
                            for group in optimizer.param_groups:
                                group["lr"] *= 0.1
                            bad_checks = 0
                    sync(device)
                    elapsed = time.perf_counter() - started
                    next_lr = optimizer.param_groups[0]["lr"]
                    writer.writerow([step, epoch, examples, block_loss, val_loss, metrics["macro_f1"], lr, next_lr, elapsed])
                    f.flush()
                    print(f"step={step} epoch={epoch} train_loss={block_loss:.4f} val_macro_f1={metrics['macro_f1']:.4f} lr={lr:.8g} next_lr={next_lr:.8g} elapsed={elapsed:.1f}s", flush=True)
                    block_sum, block_samples = 0.0, 0
                    model.train()
                if step >= 2850:
                    break
    sync(device)
    summary = {"updates": step, "epochs_started": epoch, "examples_seen": examples,
               "class_exposures": exposures, "best_validation_macro_f1": best_score,
               "elapsed_seconds": time.perf_counter() - started,
               "scope": "training, validation, data loading and checkpoint I/O; excludes model initialization"}
    (args.output / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance["best_checkpoint_sha256"] = sha256(args.output / "best_checkpoint.pt")
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Best validation macro-F1: {best_score:.4f}; outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
