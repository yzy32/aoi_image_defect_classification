"""Shared dataset, model, and evaluation helpers for classifier experiments."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

from ...evaluation import evaluate_predictions
from ...class_names import DATASET_CLASSES


class AOIDataset(Dataset):
    def __init__(self, manifest, images, size, train, dataset):
        metadata_path = Path(manifest).parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        mapping = metadata.get("label_mapping")
        self.class_names = DATASET_CLASSES[dataset]
        if mapping is not None and tuple(mapping[str(i)] for i in range(6)) != self.class_names:
            raise ValueError(f"Dataset class names do not match {metadata_path}")
        self.frame = pd.read_csv(manifest)
        if set(self.frame.columns) != {"ID", "Label"} or self.frame.ID.duplicated().any() or self.frame.isna().any().any():
            raise ValueError(f"Invalid manifest: {manifest}")
        if not self.frame.Label.isin(range(6)).all() or set(self.frame.Label) != set(range(6)):
            raise ValueError("Manifest must contain all six labels")
        if any(Path(name).name != name for name in self.frame.ID):
            raise ValueError("Invalid image ID")
        self.images = images
        operations = [transforms.Resize((size, size))]
        if train:
            operations += [transforms.RandomHorizontalFlip(0.5), transforms.RandomVerticalFlip(0.5)]
        operations += [transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
                       transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))]
        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(self.images / row.ID) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, int(row.Label), row.ID


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def make_model(architecture):
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 6)
    else:
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 6)
    return model


def validate(model, loader, device, manifest):
    model.eval()
    ids, predicted, loss_sum, seen = [], [], 0.0, 0
    with torch.no_grad():
        for images, labels, batch_ids in loader:
            logits = model(images.to(device))
            loss_sum += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
            seen += len(labels)
            ids.extend(batch_ids)
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    predictions = pd.DataFrame({"ID": ids, "prediction": predicted})
    return predictions, evaluate_predictions(manifest, predictions, loader.dataset.class_names), loss_sum / seen
