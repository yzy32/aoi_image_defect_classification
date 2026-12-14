"""Train condition C1 or C2 with repeated real training images."""
import argparse
import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from .utils.classifier.classifier import AOIDataset, make_model, sha256, sync, validate


def repeat_manifest(frame, condition, seed=42):
    """Return original rows and seeded, class-specific repeats for condition C."""
    counts = frame.Label.value_counts()
    target = int(counts.max())
    rng = np.random.default_rng(seed)
    additions = []
    for label in range(1, 6):
        candidates = frame.loc[frame.Label == label, "ID"].to_numpy()
        gap = target - len(candidates)
        sampled = rng.choice(candidates, size=gap, replace=True)
        count = (gap + 1) // 2 if condition == "C1" else gap
        additions.extend({"ID": image_id, "Label": label} for image_id in sampled[:count])
    return pd.concat([frame, pd.DataFrame(additions, columns=["ID", "Label"])], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aidea", "magnetic"), required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=("C1", "C2"), required=True)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Training random seed; must match condition A")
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
    train = AOIDataset(args.split_dir / "train.csv", args.data_dir / "train_images", 256, True, args.dataset)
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
        raise ValueError("Condition A configuration does not match the C comparison settings")
    for key, path in (("initial_state_sha256", initial_path),
                      ("split_metadata_sha256", args.split_dir / "metadata.json"),
                      ("train_manifest_sha256", args.split_dir / "train.csv"),
                      ("validation_manifest_sha256", args.split_dir / "val.csv")):
        if initial_provenance.get(key) != sha256(path):
            raise ValueError(f"Condition A provenance mismatch: {key}")
    counts = [int((train.frame.Label == label).sum()) for label in range(6)]
    train.frame = repeat_manifest(train.frame, args.condition)
    repeated_counts = [int((train.frame.Label == label).sum()) for label in range(6)]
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
              "real_class_counts": counts, "training_class_counts": repeated_counts,
              "repeat_seed": 42, "repeat_sampling": "with replacement within each training defect class",
              "partial_pool": "first ceil(gap/2) entries of the seeded full repeat pool",
              "initial_run": str(args.initial_run),
              "check_interval_updates": 95, "lr_patience_checks": 10, "lr_factor": 0.1,
              "lr_monitor": "sample-weighted mean training loss in each 95-update block",
              "checkpoint_selection": "validation macro-F1, earliest on ties", "early_stopping": False,
              "device": args.device, "split_dir": str(args.split_dir), "data_dir": str(args.data_dir),
              "flip_probabilities": {"horizontal": 0.5, "vertical": 0.5}}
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
