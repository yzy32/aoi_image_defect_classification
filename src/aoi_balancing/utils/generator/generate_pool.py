"""Generate a traceable D2 image pool and fixed D1 subset from pilot checkpoints."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
import torchvision
from PIL import Image

from ..classifier.classifier import sync
from .dcgan import build_models


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(64, 128, 256), required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--seed", type=int, default=42, help="GAN training and image generation base seed")
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--gan-runner", choices=("dcgan", "magnetic_dcgan"), default="dcgan",
                        help="GAN implementation used to create the checkpoints")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    metadata = args.split_dir / "metadata.json"
    manifest = args.split_dir / "train.csv"
    train = pd.read_csv(manifest)
    if set(train.columns) != {"ID", "Label"} or train.ID.duplicated().any() or train.isna().any().any():
        raise ValueError("Invalid frozen training manifest")
    counts = train.Label.value_counts().reindex(range(6), fill_value=0)
    if (counts == 0).any():
        raise ValueError("Training manifest must contain six classes")
    max_count = int(counts.max())
    source_hash = file_hash(Path(__file__).with_name(args.gan_runner + ".py"))
    sources = {}
    for label in range(1, 6):
        run = args.runs_dir / f"dcgan_label{label}_{args.size}_seed{args.seed}"
        config = json.loads((run / "config.json").read_text())
        provenance = json.loads((run / "provenance.json").read_text())
        timing = json.loads((run / "timing.json").read_text())
        expected = {"status": "resolution pilot", "label": label, "image_size": args.size,
                    "epochs": 100, "seed": args.seed, "benchmark_steps": None}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected GAN configuration: {run}")
        if (provenance.get("split_metadata_sha256") != file_hash(metadata)
                or provenance.get("train_manifest_sha256") != file_hash(manifest)
                or provenance.get("runner_sha256") != source_hash):
            raise ValueError(f"GAN provenance mismatch: {run}")
        if timing.get("benchmark_only") is not False:
            raise ValueError(f"GAN run is not a completed pilot: {run}")
        checkpoint = run / "checkpoint_epoch_100.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        sources[label] = {"checkpoint": str(checkpoint), "sha256": file_hash(checkpoint),
                          "gan_training_seconds": timing["elapsed_seconds"]}
    args.output.mkdir(parents=True, exist_ok=False)
    images = args.output / "images"
    images.mkdir()
    device = torch.device(args.device)
    config = {"status": "resolution pilot generation", "size": args.size, "device": args.device,
              "base_seed": args.seed, "gan_training_seed": args.seed,
              "noise_rule": "CPU torch RNG seed base_seed + label, one latent vector per image",
              "subset_rule": "first ceil(gap/2) generated images in each defect class",
              "checkpoint_epoch": 100, "manual_curation": False,
              "train_counts": counts.tolist(), "sources": sources,
              "train_manifest_sha256": file_hash(manifest), "split_metadata_sha256": file_hash(metadata),
              "python": platform.python_version(), "torch": torch.__version__,
              "torchvision": torchvision.__version__, "generator_source_sha256": source_hash,
              "generation_source_sha256": file_hash(Path(__file__))}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    d1, d2 = [], []
    sync(device)
    started = time.perf_counter()
    for label in range(1, 6):
        gap = max_count - int(counts[label])
        partial = (gap + 1) // 2
        generator, discriminator = build_models(args.size)
        del discriminator
        checkpoint_path = Path(sources[label]["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        if checkpoint.get("epoch") != 100:
            raise ValueError(f"Not an epoch-100 checkpoint: {checkpoint_path}")
        generator.load_state_dict(checkpoint["generator"], strict=True)
        del checkpoint
        generator.to(device).eval()
        rng = torch.Generator(device="cpu").manual_seed(args.seed + label)
        with torch.no_grad():
            for index in range(gap):
                noise = torch.randn((1, 100, 1, 1), generator=rng).to(device)
                generated = generator(noise).cpu().squeeze().clamp(-1, 1)
                pixels = ((generated + 1) * 127.5).round().to(torch.uint8).numpy()
                filename = f"generated_label{label}_{index:04d}.png"
                Image.fromarray(pixels, mode="L").save(images / filename)
                row = {"ID": filename, "Label": label, "path": f"images/{filename}",
                       "noise_seed": args.seed + label, "noise_index": index,
                       "image_sha256": file_hash(images / filename),
                       "checkpoint_sha256": sources[label]["sha256"]}
                d2.append(row)
                if index < partial:
                    d1.append(row)
        del generator
        sync(device)
        print(f"label={label} D1={partial} D2={gap} generated", flush=True)
    fields = ["ID", "Label", "path", "noise_seed", "noise_index", "image_sha256", "checkpoint_sha256"]
    for name, rows in (("D1", d1), ("D2", d2)):
        with (args.output / f"{name}_generated.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    sync(device)
    timing = {"generation_seconds": time.perf_counter() - started,
              "scope": "checkpoint load, image generation and saving, excludes checkpoint hashing",
              "d1_images": len(d1), "d2_images": len(d2)}
    (args.output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"D1={len(d1)} D2={len(d2)} outputs={args.output}", flush=True)


if __name__ == "__main__":
    main()
