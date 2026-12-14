"""Class-specific grayscale DCGAN pilot and resource benchmark.

Architecture and training loop adapt the PyTorch DCGAN tutorial:
https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
"""
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

from ..classifier.classifier import sha256, sync


class DefectImages(Dataset):
    def __init__(self, manifest, images, label, size):
        data = pd.read_csv(manifest)
        if set(data.columns) != {"ID", "Label"} or data.ID.duplicated().any() or data.isna().any().any():
            raise ValueError("Invalid training manifest")
        if not data.Label.isin(range(6)).all() or any(Path(x).name != x for x in data.ID):
            raise ValueError("Invalid image IDs or labels")
        self.frame = data.loc[data.Label == label].reset_index(drop=True)
        if len(self.frame) < 2:
            raise ValueError("At least two training images are required")
        self.images = images
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                             transforms.Normalize((0.5,), (0.5,))])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        with Image.open(self.images / self.frame.iloc[index].ID) as image:
            return self.transform(image.convert("L"))


class NoSingletonBatchSampler:
    """Shuffle once per epoch, merging a final singleton into the prior batch."""

    def __init__(self, count, batch_size):
        if count < 2 or batch_size < 2:
            raise ValueError("At least two samples per batch are required")
        self.count, self.batch_size = count, batch_size

    def __len__(self):
        batches = (self.count + self.batch_size - 1) // self.batch_size
        return batches - 1 if self.count > self.batch_size and self.count % self.batch_size == 1 else batches

    def __iter__(self):
        indices = torch.randperm(self.count).tolist()
        for start in range(0, self.count, self.batch_size):
            if start and self.count - start == 1:
                break
            end = min(start + self.batch_size, self.count)
            if self.count - end == 1:
                end += 1
            yield indices[start:end]


def build_models(size, nz=100, features=64):
    """Build DCGAN networks for a power-of-two 64, 128 or 256 output."""
    stages = int(np.log2(size)) - 2
    channels = features * (2 ** (stages - 1))
    generator = [nn.ConvTranspose2d(nz, channels, 4, 1, 0, bias=False),
                 nn.BatchNorm2d(channels), nn.ReLU(True)]
    for _ in range(stages - 1):
        next_channels = channels // 2
        generator += [nn.ConvTranspose2d(channels, next_channels, 4, 2, 1, bias=False),
                      nn.BatchNorm2d(next_channels), nn.ReLU(True)]
        channels = next_channels
    generator += [nn.ConvTranspose2d(channels, 1, 4, 2, 1, bias=False), nn.Tanh()]
    discriminator = [nn.Conv2d(1, features, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True)]
    channels = features
    for _ in range(stages - 1):
        next_channels = channels * 2
        discriminator += [nn.Conv2d(channels, next_channels, 4, 2, 1, bias=False),
                          nn.BatchNorm2d(next_channels), nn.LeakyReLU(0.2, True)]
        channels = next_channels
    discriminator += [nn.Conv2d(channels, 1, 4, 1, 0, bias=False)]
    return nn.Sequential(*generator), nn.Sequential(*discriminator)


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--size", type=int, choices=(64, 128, 256), required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits_origin/aidea_seed42"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="GAN training random seed")
    parser.add_argument("--benchmark-steps", type=int, default=None,
                        help="Resource-only benchmark, stopping after this many GAN iterations")
    args = parser.parse_args()
    if args.benchmark_steps is not None and args.benchmark_steps <= 0:
        parser.error("benchmark steps must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this process")
    metadata = args.split_dir / "metadata.json"
    if not metadata.is_file():
        raise FileNotFoundError("Frozen split metadata is required")
    dataset = DefectImages(args.split_dir / "train.csv", args.data_dir / "train_images", args.label, args.size)
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "mps":
        torch.mps.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator, discriminator = build_models(args.size)
    generator.apply(initialize)
    discriminator.apply(initialize)
    generator.to(device)
    discriminator.to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(dataset, batch_sampler=NoSingletonBatchSampler(len(dataset), 25), num_workers=0)
    if args.benchmark_steps is not None and args.benchmark_steps > 100 * len(loader):
        parser.error("benchmark steps cannot exceed the 100-epoch pilot budget")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {"status": "resource benchmark only" if args.benchmark_steps else "resolution pilot",
              "label": args.label, "image_size": args.size, "epochs": 100, "batch_size": 25,
              "drop_last": False, "batch_policy": "merge a singleton final batch into the preceding batch",
              "learning_rate": 0.0002, "adam_betas": [0.5, 0.999],
              "seed": args.seed, "latent_size": 100, "base_features": 64,
              "preprocessing": "grayscale, resize, normalize to [-1, 1]; no random GAN augmentation",
              "loss": "BCEWithLogitsLoss; one discriminator and one generator update per batch",
              "fixed_snapshot_epochs": [25, 50, 75, 100],
              "architecture_status": "PyTorch DCGAN tutorial adaptation; pilot candidate",
              "benchmark_steps": args.benchmark_steps, "device": args.device,
              "training_count": len(dataset), "train_manifest": str(args.split_dir / 'train.csv')}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    provenance = {"split_metadata_sha256": sha256(metadata),
                  "train_manifest_sha256": sha256(args.split_dir / "train.csv"),
                  "runner_sha256": sha256(Path(__file__))}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    env = {"platform": platform.platform(), "python": platform.python_version(),
           "torch": torch.__version__, "torchvision": torchvision.__version__, "device": args.device}
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    (args.output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    fixed_noise = torch.randn(25, 100, 1, 1, device=device)
    iterations = examples = 0
    sync(device)
    started = time.perf_counter()
    with (args.output / "history.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "iteration", "examples_seen", "d_loss", "g_loss", "elapsed_seconds"])
        for epoch in range(1, 101):
            d_sum = g_sum = 0.0
            steps_in_epoch = 0
            for real in loader:
                real = real.to(device)
                count = real.size(0)
                discriminator.zero_grad(set_to_none=True)
                d_real = discriminator(real).flatten()
                loss_real = criterion(d_real, torch.ones_like(d_real))
                noise = torch.randn(count, 100, 1, 1, device=device)
                fake = generator(noise)
                d_fake = discriminator(fake.detach()).flatten()
                loss_d = loss_real + criterion(d_fake, torch.zeros_like(d_fake))
                loss_d.backward()
                opt_d.step()
                generator.zero_grad(set_to_none=True)
                result = discriminator(fake).flatten()
                loss_g = criterion(result, torch.ones_like(result))
                loss_g.backward()
                opt_g.step()
                iterations += 1
                examples += count
                steps_in_epoch += 1
                d_sum += loss_d.item()
                g_sum += loss_g.item()
                if args.benchmark_steps is not None and iterations >= args.benchmark_steps:
                    break
            sync(device)
            elapsed = time.perf_counter() - started
            writer.writerow([epoch, iterations, examples, d_sum / steps_in_epoch, g_sum / steps_in_epoch, elapsed])
            stream.flush()
            print(f"epoch={epoch} iteration={iterations} examples={examples} d_loss={d_sum/steps_in_epoch:.4f} g_loss={g_sum/steps_in_epoch:.4f} elapsed={elapsed:.1f}s", flush=True)
            if args.benchmark_steps is None and epoch in (25, 50, 75, 100):
                torch.save({"epoch": epoch, "iteration": iterations, "generator": generator.state_dict(),
                            "discriminator": discriminator.state_dict(), "optimizer_g": opt_g.state_dict(),
                            "optimizer_d": opt_d.state_dict()}, args.output / f"checkpoint_epoch_{epoch:03d}.pt")
                generator.eval()
                with torch.no_grad():
                    sample = generator(fixed_noise).cpu()
                save_image(sample, args.output / f"fixed_noise_epoch_{epoch:03d}.png", nrow=5,
                           normalize=True, value_range=(-1, 1))
                generator.train()
            if args.benchmark_steps is not None and iterations >= args.benchmark_steps:
                break
    sync(device)
    elapsed = time.perf_counter() - started
    summary = {"benchmark_only": args.benchmark_steps is not None, "iterations": iterations,
               "generator_updates": iterations, "discriminator_updates": iterations,
               "examples_seen": examples, "elapsed_seconds": elapsed,
               "seconds_per_iteration": elapsed / iterations,
               "scope": "training loop, image loading and epoch logging; full pilot also includes snapshots; excludes model initialization",
               "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "peak_gpu_memory_note": "CUDA peak allocated by PyTorch" if device.type == "cuda" else "not measured"}
    (args.output / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Finished: {iterations} iterations; outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
