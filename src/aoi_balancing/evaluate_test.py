"""Evaluate completed classifier runs on a fixed test set"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from .utils.classifier.classifier import AOIDataset, make_model, sha256, sync, validate


CONDITIONS = ("A", "B", "C1", "C2", "D1_64", "D1_128", "D1_256", "D2_64", "D2_128", "D2_256")


def build_plan(split, runs, dataset, conditions=None):
    selected = list(CONDITIONS if conditions is None else conditions)
    if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(CONDITIONS):
        raise ValueError("Choose unique, recognized conditions")
    split_hashes = {"split_metadata_sha256": sha256(split / "metadata.json"),
                    "train_sha256": sha256(split / "train.csv"),
                    "validation_sha256": sha256(split / "val.csv"),
                    "test_sha256": sha256(split / "test.csv")}
    items, initial_hash, seed = [], None, None
    for name in selected:
        run = runs / name
        if not (run / "timing.json").is_file():
            raise FileNotFoundError(f"Completed run required for {name}: {run}")
        provenance = json.loads((run / "provenance.json").read_text())
        config = json.loads((run / "config.json").read_text())
        if config.get("architecture") != "resnet18" or config.get("size") != 256:
            raise ValueError(f"Classifier configuration mismatch: {run}")
        condition = name.split("_")[0]
        if config.get("condition") != condition or ("_" in name and config.get("generated_size") != int(name.split("_")[1])):
            raise ValueError(f"Condition configuration mismatch: {run}")
        if (provenance.get("split_metadata_sha256") != split_hashes["split_metadata_sha256"]
                or provenance.get("train_manifest_sha256") != split_hashes["train_sha256"]
                or provenance.get("validation_manifest_sha256") != split_hashes["validation_sha256"]):
            raise ValueError(f"Run provenance mismatch: {run}")
        current_initial = provenance.get("initial_state_sha256")
        current_seed = config.get("seed")
        if not current_initial or current_seed is None:
            raise ValueError(f"Missing initial state or training seed: {run}")
        if initial_hash is None:
            initial_hash, seed = current_initial, current_seed
        elif current_initial != initial_hash or current_seed != seed:
            raise ValueError(f"Initial state or training seed mismatch: {run}")
        checkpoint_path = run / "best_checkpoint.pt"
        checkpoint_hash = sha256(checkpoint_path)
        if checkpoint_hash != provenance.get("best_checkpoint_sha256"):
            raise ValueError(f"Checkpoint hash mismatch: {run}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint.get("step"), int):
            raise ValueError(f"Checkpoint step missing: {run}")
        items.append({"condition": name, "directory": name, "step": checkpoint["step"],
                      "checkpoint_sha256": checkpoint_hash})
    return {"status": "generated from completed runs before evaluation", "dataset": dataset,
            "seed": seed, "split_dir": str(split), "runs_dir": str(runs), **split_hashes,
            "initial_state_sha256": initial_hash, "runs": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aidea", "magnetic"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        help="Evaluate only these conditions; by default evaluate all ten")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    split = args.split_dir
    plan = build_plan(split, args.runs_dir, args.dataset, args.conditions)
    selected_runs = plan["runs"]
    test = AOIDataset(split / "test.csv", args.data_dir / "train_images", 256, False, args.dataset)
    train = AOIDataset(split / "train.csv", args.data_dir / "train_images", 256, False, args.dataset)
    val = AOIDataset(split / "val.csv", args.data_dir / "train_images", 256, False, args.dataset)
    if set(test.frame.ID) & (set(train.frame.ID) | set(val.frame.ID)):
        raise ValueError("Test IDs overlap training or validation IDs")
    device = torch.device(args.device)
    loader = DataLoader(test, batch_size=16, shuffle=False, num_workers=0)
    model = make_model("resnet18").to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = args.output / "evaluation_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    provenance = {"plan": str(plan_path), "plan_sha256": sha256(plan_path),
                  "conditions": [item["condition"] for item in selected_runs],
                  "test_manifest_sha256": sha256(split / "test.csv"), "device": args.device,
                  "python": platform.python_version(), "platform": platform.platform(),
                  "torch": torch.__version__, "torchvision": torchvision.__version__,
                  "runner_sha256": sha256(Path(__file__)),
                  "classifier_source_sha256": sha256(Path(__file__).parent / "utils" / "classifier" / "classifier.py"),
                  "evaluation_source_sha256": sha256(Path(__file__).with_name("evaluation.py"))}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rows = []
    for item in selected_runs:
        run = args.runs_dir / item["directory"]
        if sha256(run / "best_checkpoint.pt") != item["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after the evaluation plan was created: {run}")
        checkpoint = torch.load(run / "best_checkpoint.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("step") != item["step"]:
            raise ValueError(f"Checkpoint step mismatch: {run}")
        model.load_state_dict(checkpoint["model"], strict=True)
        sync(device)
        started = time.perf_counter()
        predictions, metrics, loss = validate(model, loader, device, test.frame)
        sync(device)
        elapsed = time.perf_counter() - started
        dest = args.output / item["condition"]
        dest.mkdir(exist_ok=False)
        predictions.to_csv(dest / "test_predictions.csv", index=False)
        metrics["sources"] = {"manifest": str(split / "test.csv"), "predictions": str(dest / "test_predictions.csv"),
                              "checkpoint": str(run / "best_checkpoint.pt"), "checkpoint_sha256": item["checkpoint_sha256"]}
        metrics["checkpoint_step"] = item["step"]
        metrics["evaluation_seconds"] = elapsed
        (dest / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        rows.append({"condition": item["condition"], "checkpoint_step": item["step"],
                     "n": metrics["n"], "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                     "detection_recall": metrics["detection_recall"],
                     "normal_false_alarm_rate": metrics["normal_false_alarm_rate"], "test_loss": loss,
                     "evaluation_seconds": elapsed})
        print(f"Evaluated {item['condition']}: n={metrics['n']}; outputs={dest}", flush=True)
    with (args.output / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed {len(rows)} evaluations: {args.output}", flush=True)


if __name__ == "__main__":
    main()
