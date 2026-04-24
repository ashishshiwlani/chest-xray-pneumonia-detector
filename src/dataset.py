"""
PyTorch Dataset and data loading utilities for chest X-ray pneumonia classification.

This module provides:
- ChestXRayDataset: Custom PyTorch Dataset class for loading X-ray images
- Transform functions: Augmentation strategies for train/val/test splits
- Data loader factory: Convenience function to create train/val/test loaders
- Class weighting: Handles the 3:1 class imbalance
"""

from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import RandomHorizontalFlip, RandomRotation, ColorJitter, Resize, ToTensor, Normalize
from PIL import Image
from tqdm import tqdm


class ChestXRayDataset(Dataset):
    """
    PyTorch Dataset for loading chest X-ray images and labels.

    The dataset expects a directory structure like:
        data/
            train/
                NORMAL/     (healthy lungs)
                PNEUMONIA/  (pneumonia-infected lungs)
            val/
                NORMAL/
                PNEUMONIA/
            test/
                NORMAL/
                PNEUMONIA/

    Attributes:
        image_paths (list): List of full paths to image files
        labels (list): List of integer labels (0=NORMAL, 1=PNEUMONIA)
        class_to_idx (dict): Maps class name to index {NORMAL: 0, PNEUMONIA: 1}
        transform (callable): Torchvision transform pipeline applied to images
    """

    # Class mapping: NORMAL=0 (negative class), PNEUMONIA=1 (positive class)
    CLASS_TO_IDX = {'NORMAL': 0, 'PNEUMONIA': 1}
    IDX_TO_CLASS = {0: 'NORMAL', 1: 'PNEUMONIA'}

    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        split: str = 'train'
    ) -> None:
        """
        Initialize the dataset by scanning the directory structure.

        Args:
            data_dir: Root directory containing train/val/test subdirectories
            transform: Torchvision transforms.Compose object to apply to images.
                      If None, only converts to tensor. Default is None.
            split: Which split to load ('train', 'val', or 'test'). Default is 'train'.

        Raises:
            ValueError: If split is not one of ('train', 'val', 'test')
            FileNotFoundError: If the expected directory structure doesn't exist
        """
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

        self.data_dir = Path(data_dir)
        self.split_dir = self.data_dir / split
        self.transform = transform
        self.class_to_idx = self.CLASS_TO_IDX

        # Check that split directory exists
        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"Split directory {self.split_dir} does not exist. "
                f"Expected structure: {data_dir}/{{train,val,test}}/{{NORMAL,PNEUMONIA}}/"
            )

        # Scan directories and build file lists
        self.image_paths: List[str] = []
        self.labels: List[int] = []

        # Walk through NORMAL and PNEUMONIA subdirectories
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.split_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Class directory {class_dir} does not exist")

            # Find all image files (.jpg, .jpeg, .png)
            image_extensions = {'.jpg', '.jpeg', '.png'}
            image_files = [
                f for f in class_dir.glob('*')
                if f.suffix.lower() in image_extensions
            ]

            # Add to our lists
            for img_path in sorted(image_files):
                self.image_paths.append(str(img_path))
                self.labels.append(class_idx)

    def __len__(self) -> int:
        """Return the total number of images in this split."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Load and return a single sample.

        Args:
            idx: Index of the sample to load

        Returns:
            Tuple of (image_tensor, label, filepath):
                - image_tensor: (C, H, W) torch.Tensor with dtype float32
                - label: int, 0 for NORMAL or 1 for PNEUMONIA
                - filepath: str, absolute path to the original image file

        Raises:
            IOError: If the image file cannot be read
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image from disk using PIL
        # Convert to RGB to ensure consistent channel dimension (some X-rays might be grayscale)
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise IOError(f"Failed to load image from {img_path}: {e}")

        # Apply transforms if provided
        # Common transforms: resize to 224x224, normalize with ImageNet stats
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Fallback: just convert to tensor if no transform specified
            image = ToTensor()(image)

        return image, label, img_path


def get_transforms(split: str = 'train') -> transforms.Compose:
    """
    Create a torchvision transforms pipeline appropriate for the given split.

    Design rationale:
    - Train: Use data augmentation to reduce overfitting and improve robustness
      * RandomHorizontalFlip: X-rays are often horizontally symmetric (both lungs)
      * RandomRotation: Lungs might be slightly tilted in different scans
      * ColorJitter: Brightness variations due to different scanner settings
    - Val/Test: No augmentation, only standardization for fair evaluation

    Args:
        split: 'train', 'val', or 'test'. Default is 'train'.

    Returns:
        transforms.Compose object ready to apply to PIL images

    Raises:
        ValueError: If split is not one of ('train', 'val', 'test')
    """
    if split not in ('train', 'val', 'test'):
        raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

    # ImageNet normalization statistics
    # These are empirically-derived from millions of natural images
    # They work well as a transfer learning baseline for medical images too
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    if split == 'train':
        # Augmentation pipeline for training
        # Resize to 224x224: Standard input for ResNet18
        # Data augmentation helps prevent overfitting on the limited medical data
        return transforms.Compose([
            RandomHorizontalFlip(p=0.5),          # 50% chance to flip left-right
            RandomRotation(degrees=10),            # Rotate by up to ±10 degrees
            ColorJitter(
                brightness=0.2,                    # Brightness variation ±20%
                contrast=0.2,                      # Contrast variation ±20%
                saturation=0.1                     # Saturation variation ±10%
            ),
            Resize((224, 224)),                   # Resize to ResNet input size
            ToTensor(),                           # Convert PIL Image to [0,1] float tensor
            Normalize(
                mean=IMAGENET_MEAN,               # Subtract mean (standardize each channel)
                std=IMAGENET_STD                  # Divide by std (rescale to ~[-3, 3])
            )
        ])
    else:
        # Validation/test pipeline: deterministic, no augmentation
        # We want to evaluate on clean images without artificial variations
        return transforms.Compose([
            Resize((224, 224)),                   # Same resize as training
            ToTensor(),
            Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD
            )
        ])


def get_class_weights(dataset: ChestXRayDataset) -> torch.Tensor:
    """
    Compute class weights to handle imbalanced data.

    Why class weights? The dataset has ~3x more PNEUMONIA samples than NORMAL.
    Without weighting, the model would achieve high accuracy by predicting
    PNEUMONIA for everything. Weights force the model to care equally about
    both classes during training.

    Formula: weight[i] = num_samples / (num_classes * num_samples_in_class[i])

    Args:
        dataset: ChestXRayDataset instance to analyze

    Returns:
        torch.Tensor of shape (2,) containing weights [weight_NORMAL, weight_PNEUMONIA]
        Rarer class gets higher weight.
    """
    labels = np.array(dataset.labels)

    # Count samples per class
    num_normal = np.sum(labels == 0)
    num_pneumonia = np.sum(labels == 1)
    num_total = len(labels)
    num_classes = 2

    # Compute weights so that rarer class contributes more to loss
    # weight = 1 / (relative frequency)
    weight_normal = num_total / (num_classes * num_normal)
    weight_pneumonia = num_total / (num_classes * num_pneumonia)

    # Convert to tensor (will be used in torch.nn.CrossEntropyLoss)
    weights = torch.tensor(
        [weight_normal, weight_pneumonia],
        dtype=torch.float32
    )

    return weights


def get_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.

    Args:
        data_dir: Root directory containing train/val/test subdirectories
        batch_size: Number of samples per batch. Default is 32.
                   Larger batches: faster GPU throughput but use more VRAM
                   Smaller batches: noisier gradients but better generalization
        num_workers: Number of worker processes for data loading. Default is 4.
                    Set to 0 on Windows or if experiencing issues.

    Returns:
        Tuple of (train_loader, val_loader, test_loader)

    Example:
        >>> train_dl, val_dl, test_dl = get_data_loaders('data/', batch_size=32)
        >>> for images, labels, filepaths in train_dl:
        ...     # images: (32, 3, 224, 224), labels: (32,), filepaths: (32,)
    """
    # Create datasets with appropriate transforms
    train_dataset = ChestXRayDataset(
        data_dir,
        transform=get_transforms('train'),
        split='train'
    )
    val_dataset = ChestXRayDataset(
        data_dir,
        transform=get_transforms('val'),
        split='val'
    )
    test_dataset = ChestXRayDataset(
        data_dir,
        transform=get_transforms('test'),
        split='test'
    )

    # Create DataLoaders
    # shuffle=True for train: randomize order to decorrelate batches
    # shuffle=False for val/test: deterministic order for reproducibility
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Speed up transfer from CPU to GPU
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
