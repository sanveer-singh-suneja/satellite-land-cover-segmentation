"""
dataset.py — EuroSAT Dataset Loader

EuroSAT is a satellite image dataset of 27,000 labelled patches (64×64 px)
across 10 land cover classes, derived from Sentinel-2 imagery.

Download: https://madm.dfki.de/files/sentinel/EuroSAT.zip  (~90MB)
Place the unzipped EuroSAT/ folder inside data/ so the structure is:
    data/EuroSAT/AnnualCrop/...
    data/EuroSAT/Forest/...
    ...
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np


# ── Class mapping ─────────────────────────────────────────────────────────────
CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}

# Human-readable grouped labels for reporting
LAND_COVER_GROUPS = {
    'Vegetation' : ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Pasture', 'PermanentCrop'],
    'Built-up'   : ['Highway', 'Industrial', 'Residential'],
    'Water'      : ['River', 'SeaLake'],
}


# ── Transforms ────────────────────────────────────────────────────────────────
def get_transforms(image_size=64, augment=False):
    """
    Return train and validation transforms.

    Args:
        image_size : resize target (EuroSAT is already 64×64)
        augment    : apply random flips + colour jitter for training
    """
    base = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.3444, 0.3803, 0.4078],   # EuroSAT RGB channel stats
            std =[0.2026, 0.1365, 0.1153]
        )
    ]
    if augment:
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
        return transforms.Compose(aug + base)
    return transforms.Compose(base)


# ── Dataset ───────────────────────────────────────────────────────────────────
class EuroSATDataset(Dataset):
    """
    PyTorch Dataset for the EuroSAT land cover classification dataset.

    Args:
        root      : path to the EuroSAT/ folder
        transform : torchvision transform pipeline
    """

    def __init__(self, root: str, transform=None):
        self.root      = root
        self.transform = transform
        self.samples   = []   # list of (image_path, class_index)

        for cls_name in CLASSES:
            cls_dir = os.path.join(root, cls_name)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(
                    f"Class folder not found: {cls_dir}\n"
                    f"Make sure EuroSAT is extracted to {root}"
                )
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
                    self.samples.append((
                        os.path.join(cls_dir, fname),
                        CLASS_TO_IDX[cls_name]
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── DataLoaders ───────────────────────────────────────────────────────────────
def get_dataloaders(
    data_root   : str,
    image_size  : int  = 64,
    batch_size  : int  = 64,
    val_split   : float = 0.15,
    test_split  : float = 0.10,
    num_workers : int  = 2,
    seed        : int  = 42,
):
    """
    Build train / val / test DataLoaders for EuroSAT.

    Returns:
        train_loader, val_loader, test_loader
    """
    full_dataset = EuroSATDataset(data_root, transform=None)   # no transform yet
    n            = len(full_dataset)
    n_test       = int(n * test_split)
    n_val        = int(n * val_split)
    n_train      = n - n_val - n_test

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # Apply separate transforms (augmentation only on train)
    train_ds.dataset = EuroSATDataset(data_root, transform=get_transforms(image_size, augment=True))
    val_ds.dataset   = EuroSATDataset(data_root, transform=get_transforms(image_size, augment=False))
    test_ds.dataset  = EuroSATDataset(data_root, transform=get_transforms(image_size, augment=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"Dataset split — Train: {n_train} | Val: {n_val} | Test: {n_test}")
    return train_loader, val_loader, test_loader
