"""Dataset and DataLoader for the Oxford IIIT Pet dataset.

Loads cat and dog images, resizes them, normalizes to [0, 1],
and splits into train / validation sets.
"""

import os
import random
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class PetDataset(Dataset):
    """PyTorch Dataset for Oxford IIIT Pet images.

    Loads JPEG images from a directory, resizes to target_size x target_size,
    and normalizes pixel values to [0, 1].

    The dataset stores the category label ("cat" or "dog") for each image,
    determined by filename convention: cat images start with an uppercase letter
    (e.g., Abyssinian_001.jpg), dog images start with a lowercase letter
    (e.g., american_bulldog_001.jpg) — following the Oxford IIIT Pet naming.

    Args:
        image_paths: List of absolute paths to image files.
        target_size: Square output size (default 128).
        augment: Apply random horizontal flips during training (default False).
    """

    def __init__(
        self,
        image_paths: list[str],
        target_size: int = 128,
        augment: bool = False,
    ):
        self.image_paths = image_paths
        self.target_size = target_size
        self.augment = augment

        base_transforms = [
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),  # Converts PIL [0, 255] -> float [0, 1]
        ]
        if augment:
            base_transforms.insert(0, transforms.RandomHorizontalFlip())

        self.transform = transforms.Compose(base_transforms)

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _is_cat(path: str) -> bool:
        """Return True if file is a cat image (uppercase first letter)."""
        name = Path(path).stem  # e.g. "Abyssinian_001"
        return name[0].isupper()

    def get_category(self, idx: int) -> str:
        """Return 'cat' or 'dog' for item at index idx."""
        return "cat" if self._is_cat(self.image_paths[idx]) else "dog"

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        """Load and return (image_tensor, category).

        Returns:
            image: Float tensor (3, H, W) in [0, 1].
            category: 'cat' or 'dog'.
        """
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Return a black image as fallback so training isn't interrupted
            img = Image.new("RGB", (self.target_size, self.target_size), color=0)

        image = self.transform(img)
        category = "cat" if self._is_cat(path) else "dog"
        return image, category


def _collect_image_paths(data_dir: str) -> tuple[list[str], list[str]]:
    """Scan data_dir recursively for .jpg/.jpeg/.png files.

    Returns:
        Tuple of (cat_paths, dog_paths).
    """
    cat_paths: list[str] = []
    dog_paths: list[str] = []

    supported = {".jpg", ".jpeg", ".png", ".bmp"}
    for root, _, files in os.walk(data_dir):
        for fname in sorted(files):
            # Skip macOS AppleDouble metadata files
            if fname.startswith("._"):
                continue
            if Path(fname).suffix.lower() not in supported:
                continue
            full = os.path.join(root, fname)
            if fname[0].isupper():
                cat_paths.append(full)
            else:
                dog_paths.append(full)

    return cat_paths, dog_paths


def build_dataloaders(
    data_dir: str,
    image_size: int = 128,
    val_split: float = 0.2,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, dict]:
    """Build train and validation DataLoaders from the Oxford IIIT Pet directory.

    The split is performed independently within cats and dogs to preserve the
    class ratio in both sets.

    Args:
        data_dir: Root directory containing pet images (or subdirectories).
        image_size: Square image size after resizing.
        val_split: Fraction of images to use for validation (default 0.2).
        batch_size: Batch size for both loaders.
        num_workers: Number of DataLoader worker processes.
        seed: Random seed for reproducible splits.

    Returns:
        Tuple of (train_loader, val_loader, info_dict).
        info_dict contains counts: total, train, val, cats, dogs.

    Raises:
        FileNotFoundError: If data_dir does not exist or contains no images.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}\n"
            "Run: python main.py --setup-data  to copy the dataset first."
        )

    cat_paths, dog_paths = _collect_image_paths(data_dir)
    total = len(cat_paths) + len(dog_paths)

    if total == 0:
        raise FileNotFoundError(
            f"No images found in {data_dir}. "
            "Check that the dataset was copied correctly."
        )

    rng = random.Random(seed)

    def split(paths: list[str]) -> tuple[list[str], list[str]]:
        shuffled = paths[:]
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_split))
        return shuffled[n_val:], shuffled[:n_val]

    cat_train, cat_val = split(cat_paths)
    dog_train, dog_val = split(dog_paths)

    train_paths = cat_train + dog_train
    val_paths = cat_val + dog_val

    rng.shuffle(train_paths)
    rng.shuffle(val_paths)

    train_dataset = PetDataset(train_paths, target_size=image_size, augment=True)
    val_dataset = PetDataset(val_paths, target_size=image_size, augment=False)

    # Use pin_memory only when CUDA is available (speeds up GPU transfer)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    info = {
        "total": total,
        "train": len(train_paths),
        "val": len(val_paths),
        "cats": len(cat_paths),
        "dogs": len(dog_paths),
    }

    return train_loader, val_loader, info


def copy_dataset(source_path: str, dest_dir: str) -> None:
    """Copy Oxford IIIT Pet dataset from source to dest_dir.

    Args:
        source_path: Path to existing dataset (flat or structured).
        dest_dir: Destination directory (created if missing).
    """
    import shutil

    if not os.path.isdir(source_path):
        raise FileNotFoundError(f"Source dataset not found: {source_path}")

    os.makedirs(dest_dir, exist_ok=True)
    print(f"Copying dataset from {source_path} to {dest_dir} ...")

    copied = 0
    supported = {".jpg", ".jpeg", ".png", ".bmp"}
    for root, _, files in os.walk(source_path):
        for fname in files:
            if Path(fname).suffix.lower() not in supported:
                continue
            src = os.path.join(root, fname)
            # Keep just the filename (flatten into dest_dir)
            dst = os.path.join(dest_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1

    print(f"Copied {copied} images to {dest_dir}.")
