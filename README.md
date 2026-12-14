# Generative Data Balancing for AOI Defect Classification

This package contains the training and evaluation code for experiments on the AIdea AOI and Magnetic Tile datasets. It compares a real-only ResNet-18 classifier (A), class-weighted loss (B), repeated sampling at partial and complete balance (C1/C2), and class-specific DCGAN augmentation (D1/D2). The paper reports three training seeds (42, 123, 2024) on one fixed split per dataset and DCGAN output sizes of 64, 128, and 256 pixels.

## Setup

Use Python 3.11 or newer from the package directory. Select a PyTorch/torchvision build appropriate for your operating system and CPU, CUDA, or Apple MPS device.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train]'
python -m pip freeze > environment.txt
```

Commands below use `cpu` for portability; replace it with `cuda` or `mps` where available. Full experiments require substantial compute and storage. All commands must be run from this directory. Output paths must be new: the runners refuse to overwrite existing experiments.

Pass `--data-dir` explicitly using the paths shown below. Magnetic Tile preparation also supports `--audit` with only `--root`.

Datasets under `data/` are not included in the repository. Download them separately and keep them at the paths shown below.

After extracting both datasets, the expected layout is:

```text
data/
└── raw/
    ├── aidea/
    │   ├── train.csv
    │   └── train_images/
    └── magnetic/
        ├── MT_Free/
        ├── MT_Blowhole/
        ├── MT_Break/
        ├── MT_Crack/
        ├── MT_Fray/
        └── MT_Uneven/
```

The preparation commands create prepared data and splits separately.

## Obtain and prepare data

### AIdea AOI

Obtain the 2,528 labeled original training images and `train.csv` from the [AIdea AOI dataset](https://aidea-web.tw/topic/a49e3f76-69c9-4a4a-bcfc-c882840b3f27), subject to its access terms.

To create a split, run:

```bash
python -m aoi_balancing.utils.prepare.aidea_prepare split \
  --data-dir data/raw/aidea \
  --split-dir data/splits/aidea_seed42 --seed 42
```

The `split` command requires a new output directory and does not overwrite the supplied split.


### Magnetic Tile

Obtain the [Magnetic Tile dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.) under its applicable terms and place its `MT_Free`, `MT_Blowhole`, `MT_Break`, `MT_Crack`, `MT_Fray`, and `MT_Uneven` folders under `data/raw/magnetic/`. The upstream repository is Huang, Qiu, and Yuan, *Surface defect saliency of magnetic tile*, The Visual Computer 36, 85–96 (2020), DOI: 10.1007/s00371-018-1588-5.

The preparation command creates a **new** prepared data directory and a **new split**; it refuses to overwrite either destination. Compare its three manifests with the original split before continuing; stop if they differ. The original split metadata must remain unchanged.

Keep the prepared copy outside `data/raw/`: the raw directory contains the source dataset, while `data/magnetic_tile_prepared/` contains the images and labels arranged for training.

```bash
python -m aoi_balancing.utils.prepare.magnetic_prepare \
  --root data/raw/magnetic \
  --data-dir data/magnetic_tile_prepared \
  --split-dir data/splits/magnetic_tile_seed42 --seed 42
```


## Train classifiers and generators

The commands below illustrate the full training sequence for **one dataset and one training seed**. To cover both datasets and all three training seeds, repeat with the corresponding settings. Do not change the frozen split seed.

`SPLIT_DIR` contains `train.csv`, `val.csv`, and `test.csv`, which list image filenames and labels, plus `metadata.json`; it does not contain the images. Training and evaluation read each listed image from `DATA_DIR/train_images/`. Use `data/raw/aidea` as `DATA_DIR` for AIdea and `data/magnetic_tile_prepared` for Magnetic Tile.

### A, B, C1, and C2

Train A first; B, C, and D reload its saved initial classifier state and verify its provenance. The classifier code uses a fully fine-tuned ImageNet-pretrained ResNet-18, 256-pixel inputs, batch size 16, and validation every 95 updates. Checkpoint selection uses validation macro-F1.

```bash
# Select AIdea:
DATA_DIR=data/raw/aidea
SPLIT_DIR=data/splits/aidea_seed42
DATASET=aidea
GAN_RUNNER=dcgan

# For Magnetic Tile, use these values instead:
# DATA_DIR=data/magnetic_tile_prepared
# SPLIT_DIR=data/splits/magnetic_tile_seed42
# DATASET=magnetic
# GAN_RUNNER=magnetic_dcgan

DEVICE=cpu # options: mps, cpu, cuda
SEED=42  # Repeat for 123 and 2024
RUNS="outputs/runs/${DATASET}_seed${SEED}"

python -m aoi_balancing.exp_a --dataset "$DATASET" --device "$DEVICE" --seed "$SEED" \
  --split-dir "$SPLIT_DIR" --data-dir "$DATA_DIR" --output "$RUNS/A"

python -m aoi_balancing.exp_b --dataset "$DATASET" --device "$DEVICE" --seed "$SEED" \
  --split-dir "$SPLIT_DIR" --data-dir "$DATA_DIR" \
  --initial-run "$RUNS/A" --output "$RUNS/B"

for condition in C1 C2; do
  python -m aoi_balancing.exp_c --dataset "$DATASET" --device "$DEVICE" --seed "$SEED" \
    --condition "$condition" --split-dir "$SPLIT_DIR" --data-dir "$DATA_DIR" \
    --initial-run "$RUNS/A" --output "$RUNS/$condition" || break
done
```

### D1/D2

The following sequence has three stages for each image size:

1. **Train the DCGANs:** Train one generator and discriminator for each defect class, using **training images only**.
2. **Generate images:** Use the epoch-100 generator checkpoints to create a complete synthetic image pool (D2) and a partial subset (D1).
3. **Train the classifiers:** Train D1 and D2 ResNet-18 classifiers using real training images together with their respective generated images. Both classifiers start from condition A's saved initial state.

The example runs all three sizes (64, 128, and 256 pixels) for the selected dataset and seed. Complete condition A first; the training and generation stages require new output directories.

```bash
DATA_DIR=data/raw/aidea
SPLIT_DIR=data/splits/aidea_seed42
DATASET=aidea
GAN_RUNNER=dcgan

# For Magnetic Tile, use these values instead:
# DATA_DIR=data/magnetic_tile_prepared
# SPLIT_DIR=data/splits/magnetic_tile_seed42
# DATASET=magnetic
# GAN_RUNNER=magnetic_dcgan

DEVICE=cpu # options: mps, cpu, cuda
SEED=42  # Repeat for 123 and 2024
RUNS="outputs/runs/${DATASET}_seed${SEED}"

GAN_RUNS="outputs/runs/${DATASET}_gan_seed${SEED}"
for size in 64 128 256; do
  for label in 1 2 3 4 5; do
    python -m "aoi_balancing.utils.generator.$GAN_RUNNER" --device "$DEVICE" --seed "$SEED" \
      --size "$size" --label "$label" --split-dir "$SPLIT_DIR" --data-dir "$DATA_DIR" \
      --output "$GAN_RUNS/dcgan_label${label}_${size}_seed${SEED}" || exit 1
  done
  pool="data/generated/${DATASET}_${size}_seed${SEED}"
  python -m aoi_balancing.utils.generator.generate_pool --device "$DEVICE" --seed "$SEED" \
    --size "$size" --gan-runner "$GAN_RUNNER" --runs-dir "$GAN_RUNS" \
    --split-dir "$SPLIT_DIR" --output "$pool" || exit 1
  for condition in D1 D2; do
    python -m aoi_balancing.exp_d --dataset "$DATASET" --device "$DEVICE" --seed "$SEED" \
      --condition "$condition" --pool "$pool" --split-dir "$SPLIT_DIR" \
      --data-dir "$DATA_DIR" --initial-run "$RUNS/A" \
      --output "$RUNS/${condition}_${size}" || exit 1
  done
done
```

## Test evaluation and figures

Evaluate the trained classifiers on the test split to calculate their performance metrics. For each selected condition, the evaluator generates predictions and calculates macro-F1, accuracy, per-class recall, detection recall, the normal-class false alarm rate, and a confusion matrix. Detection recall is TP / (TP + FN), where TP counts truly defective images (labels 1–5) predicted as any defect (labels 1–5), and FN counts truly defective images predicted as normal (label 0). Results are saved as `test_predictions.csv` and `test_metrics.json` for each condition, with a `summary.csv` comparing the conditions. The evaluator also checks run provenance and saves an `evaluation_plan.json` identifying the checkpoints used.

`utils/plot/confusion_matrices.py` reads the evaluated conditions from one evaluation directory and verifies each confusion matrix against its saved predictions and test manifest. It does not generate model predictions.

By default, the evaluator runs all ten conditions; use `--conditions` to select a subset.

```bash
DATA_DIR=data/raw/aidea
SPLIT_DIR=data/splits/aidea_seed42
DATASET=aidea
GAN_RUNNER=dcgan

# For Magnetic Tile, use these values instead:
# DATA_DIR=data/magnetic_tile_prepared
# SPLIT_DIR=data/splits/magnetic_tile_seed42
# DATASET=magnetic
# GAN_RUNNER=magnetic_dcgan

DEVICE=cpu # options: mps, cpu, cuda
SEED=42  # Repeat for 123 and 2024
RUNS="outputs/runs/${DATASET}_seed${SEED}"

python -m aoi_balancing.evaluate_test --dataset "$DATASET" --device "$DEVICE" \
  --split-dir "$SPLIT_DIR" --data-dir "$DATA_DIR" \
  --runs-dir "$RUNS" --output "outputs/evaluations/${DATASET}_seed${SEED}" \
  --conditions A B C1 C2 D1_64 D1_128 D1_256 D2_64 D2_128 D2_256

python -m aoi_balancing.utils.plot.confusion_matrices \
  "outputs/evaluations/${DATASET}_seed${SEED}/figures" \
  --evaluation-dir "outputs/evaluations/${DATASET}_seed${SEED}" --combined
```
