"""Train condition A with the agreed fixed-update classifier protocol."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aidea", "magnetic"), required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Training random seed; the split is unchanged")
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
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "mps":
        torch.mps.manual_seed(args.seed)
    model = make_model("resnet18")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {"condition": "A", "architecture": "resnet18", "weights": "IMAGENET1K_V1",
              "size": 256, "batch_size": 16, "seed": args.seed, "optimizer": "Adam",
              "learning_rate": 0.001, "loss": "unweighted cross entropy", "max_updates": 2850,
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
    torch.save(model.state_dict(), args.output / "initial_state.pt")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    provenance = {"git_revision": revision.stdout.strip() or None,
                  "note": "Working tree may contain uncommitted changes; see recorded source hashes.",
                  "runner_sha256": sha256(Path(__file__)),
                  "classifier_source_sha256": sha256(Path(__file__).parent / "utils" / "classifier" / "classifier.py"),
                  "evaluation_source_sha256": sha256(Path(__file__).with_name("evaluation.py")),
                  "split_metadata_sha256": sha256(args.split_dir / "metadata.json"),
                  "train_manifest_sha256": sha256(args.split_dir / "train.csv"),
                  "validation_manifest_sha256": sha256(args.split_dir / "val.csv"),
                  "initial_state_sha256": sha256(args.output / "initial_state.pt")}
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
