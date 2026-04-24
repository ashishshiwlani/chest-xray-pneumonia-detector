"""
Unit tests for dataset module.

Tests cover:
- Transform correctness (shape, dtype, normalization)
- Class weight computation
- Dataset class loading
"""

import pytest
import torch
import numpy as np
from PIL import Image
from unittest.mock import Mock, patch
from torchvision import transforms

from src.dataset import get_transforms, get_class_weights, ChestXRayDataset


class TestTransforms:
    """Test transform pipelines."""

    def test_transforms_train_returns_correct_shape(self):
        """Train transforms should return (3, 224, 224) float tensor."""
        # Create random PIL image
        img = Image.new('RGB', (224, 224), color=(100, 100, 100))

        # Apply train transforms
        transform = get_transforms('train')
        output = transform(img)

        # Check shape and dtype
        assert output.shape == (3, 224, 224), f"Expected (3, 224, 224), got {output.shape}"
        assert output.dtype == torch.float32, f"Expected float32, got {output.dtype}"

    def test_transforms_val_returns_correct_shape(self):
        """Val transforms should return (3, 224, 224) float tensor."""
        img = Image.new('RGB', (224, 224), color=(100, 100, 100))

        transform = get_transforms('val')
        output = transform(img)

        assert output.shape == (3, 224, 224)
        assert output.dtype == torch.float32

    def test_transforms_test_returns_correct_shape(self):
        """Test transforms should return (3, 224, 224) float tensor."""
        img = Image.new('RGB', (224, 224), color=(100, 100, 100))

        transform = get_transforms('test')
        output = transform(img)

        assert output.shape == (3, 224, 224)
        assert output.dtype == torch.float32

    def test_transforms_normalize_in_expected_range(self):
        """After ImageNet normalization, values should be in ~[-3, 3] range."""
        # Create image with mid-range pixel values
        img = Image.new('RGB', (224, 224), color=(128, 128, 128))

        transform = get_transforms('val')  # No augmentation
        output = transform(img)

        # ImageNet normalization should shift values to roughly [-3, 3]
        assert output.min() < 0, "Normalized image should have negative values"
        assert output.max() < 3, "Normalized image should have values < 3"
        assert -4 < output.min() < -0.5, "Normalized image should have reasonable min"

    def test_invalid_split_raises_error(self):
        """Invalid split name should raise ValueError."""
        with pytest.raises(ValueError):
            get_transforms('invalid_split')


class TestClassWeights:
    """Test class weight computation."""

    def test_get_class_weights_returns_two_weights(self):
        """Class weights should return tensor of shape (2,)."""
        # Mock dataset
        mock_dataset = Mock()
        mock_dataset.labels = [0] * 100 + [1] * 300  # 100 NORMAL, 300 PNEUMONIA

        weights = get_class_weights(mock_dataset)

        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (2,)
        assert weights.dtype == torch.float32

    def test_rarer_class_has_higher_weight(self):
        """Minority class should have higher weight."""
        # NORMAL is rarer (100 vs 300)
        mock_dataset = Mock()
        mock_dataset.labels = [0] * 100 + [1] * 300

        weights = get_class_weights(mock_dataset)

        # NORMAL (class 0) is rarer, should have higher weight
        assert weights[0] > weights[1], \
            f"Rarer class should have higher weight: {weights[0]} vs {weights[1]}"

    def test_weight_scale_matches_imbalance(self):
        """Weight should be inversely proportional to class frequency."""
        # 3:1 imbalance
        mock_dataset = Mock()
        mock_dataset.labels = [0] * 100 + [1] * 300

        weights = get_class_weights(mock_dataset)

        # Weight ratio should be inverse of frequency ratio
        # PNEUMONIA is 3x more frequent, so should have 1/3 the weight
        weight_ratio = weights[0].item() / weights[1].item()
        assert 2.5 < weight_ratio < 3.5, \
            f"Weight ratio should be ~3, got {weight_ratio}"

    def test_weight_balances_class_contribution(self):
        """Weights should balance class contribution to loss."""
        # If we have 100 NORMAL and 300 PNEUMONIA samples,
        # weighted loss should give equal importance to each class
        mock_dataset = Mock()
        mock_dataset.labels = [0] * 100 + [1] * 300

        weights = get_class_weights(mock_dataset)

        # Total weighted samples per class should be equal
        normal_weighted = 100 * weights[0].item()
        pneumonia_weighted = 300 * weights[1].item()

        ratio = normal_weighted / pneumonia_weighted
        assert 0.95 < ratio < 1.05, \
            f"Weighted samples should be balanced, ratio={ratio}"


class TestChestXRayDataset:
    """Test dataset class."""

    def test_invalid_split_raises_error(self):
        """Invalid split should raise ValueError."""
        with pytest.raises(ValueError):
            ChestXRayDataset('data/', split='invalid')

    def test_dataset_returns_correct_types(self):
        """__getitem__ should return (tensor, int, str)."""
        # Mock a simple dataset
        with patch.object(ChestXRayDataset, '__init__', lambda x, *args, **kwargs: None):
            dataset = ChestXRayDataset.__new__(ChestXRayDataset)
            dataset.image_paths = ['test.jpg']
            dataset.labels = [0]
            dataset.transform = transforms.ToTensor()

            # Mock Image.open
            with patch('src.dataset.Image.open') as mock_open:
                mock_open.return_value = Image.new('RGB', (224, 224))

                image, label, path = dataset[0]

                assert isinstance(image, torch.Tensor)
                assert isinstance(label, int)
                assert isinstance(path, str)

    def test_dataset_applies_transform(self):
        """Transform should be applied to images."""
        with patch.object(ChestXRayDataset, '__init__', lambda x, *args, **kwargs: None):
            dataset = ChestXRayDataset.__new__(ChestXRayDataset)
            dataset.image_paths = ['test.jpg']
            dataset.labels = [1]
            dataset.transform = get_transforms('val')

            with patch('src.dataset.Image.open') as mock_open:
                mock_open.return_value = Image.new('RGB', (224, 224))

                image, label, path = dataset[0]

                # Should be normalized (not 0-1 range)
                assert image.min() < 0 or image.max() > 1, \
                    "Transform should normalize image (values outside [0,1])"
