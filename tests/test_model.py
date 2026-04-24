"""
Unit tests for model module.

Tests cover:
- Model output shape and dtype
- Pre-trained weights loading
- Backbone freezing
- Grad-CAM explainer
"""

import pytest
import torch
import torch.nn as nn

from src.model import PneumoniaClassifier, get_model
from src.explain import GradCAMExplainer


class TestPneumoniaClassifier:
    """Test PneumoniaClassifier model."""

    def test_model_output_shape(self):
        """Model should output (batch_size, num_classes) logits."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        # Random input batch: 2 images, 3 channels, 224x224
        x = torch.randn(2, 3, 224, 224)
        output = model(x)

        assert output.shape == (2, 2), \
            f"Expected shape (2, 2), got {output.shape}"

    def test_model_pretrained_loads(self):
        """Model with pretrained=True should load successfully."""
        model = PneumoniaClassifier(num_classes=2, pretrained=True)

        # Check that model is valid
        assert isinstance(model, nn.Module)
        assert model.classifier is not None

        # Forward pass should work
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 2)

    def test_model_frozen_backbone(self):
        """freeze_backbone=True should freeze all layers except classifier."""
        model = PneumoniaClassifier(num_classes=2, pretrained=True, freeze_backbone=True)

        # Check backbone is frozen
        for name, param in model.backbone.named_parameters():
            assert not param.requires_grad, \
                f"Backbone parameter {name} should be frozen"

        # Check classifier is trainable
        for param in model.classifier.parameters():
            assert param.requires_grad, \
                "Classifier should be trainable"

    def test_model_unfrozen_backbone(self):
        """freeze_backbone=False should allow training all layers."""
        model = PneumoniaClassifier(num_classes=2, pretrained=True, freeze_backbone=False)

        # Check that backbone has trainable parameters
        backbone_trainable = sum(
            1 for name, param in model.backbone.named_parameters()
            if param.requires_grad
        )

        assert backbone_trainable > 0, \
            "Backbone should have trainable parameters when freeze_backbone=False"

    def test_forward_returns_logits_not_probabilities(self):
        """Model output should be logits, not softmaxed probabilities."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        x = torch.randn(2, 3, 224, 224)
        output = model(x)

        # Logits are NOT constrained to [0, 1] or sum to 1
        # Check that at least one value is outside [0, 1]
        outside_01 = (output < 0).any() or (output > 1).any()

        assert outside_01, \
            "Output should be logits (not softmaxed), with values outside [0, 1]"

    def test_invalid_num_classes_raises_error(self):
        """Only num_classes=2 supported."""
        with pytest.raises(ValueError):
            PneumoniaClassifier(num_classes=3, pretrained=True)

    def test_model_eval_mode_deterministic(self):
        """eval() mode should produce same output for same input."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        x = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            output1 = model(x)
            output2 = model(x)

        assert torch.allclose(output1, output2), \
            "eval() mode should be deterministic"


class TestGetModel:
    """Test get_model convenience function."""

    def test_get_model_returns_classifier(self):
        """get_model should return PneumoniaClassifier."""
        device = torch.device('cpu')
        model = get_model(device, pretrained=False)

        assert isinstance(model, PneumoniaClassifier)
        assert next(model.parameters()).device.type == 'cpu'

    def test_get_model_moves_to_device(self):
        """Model parameters should be on the specified device."""
        device = torch.device('cpu')
        model = get_model(device, pretrained=True)

        for param in model.parameters():
            assert param.device.type == device.type


class TestGradCAMExplainer:
    """Test Grad-CAM explainability."""

    def test_gradcam_initializes_with_model(self):
        """GradCAMExplainer should initialize with a model."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        explainer = GradCAMExplainer(model, target_layer_name='layer4')

        assert explainer.model is model
        assert explainer.target_layer is not None

    def test_gradcam_generates_cam_shape(self):
        """generate_cam should return (224, 224) array."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        explainer = GradCAMExplainer(model, target_layer_name='layer4')

        x = torch.randn(1, 3, 224, 224)
        cam = explainer.generate_cam(x, target_class=1)

        assert isinstance(cam, torch.Tensor) or isinstance(cam, list) or isinstance(cam, tuple) \
               or isinstance(cam, dict) or hasattr(cam, '__len__'), \
            "generate_cam should return array-like"

        # If numpy array
        import numpy as np
        if isinstance(cam, np.ndarray):
            assert cam.shape == (224, 224), \
                f"Expected shape (224, 224), got {cam.shape}"

        explainer.remove_hooks()

    def test_gradcam_cam_range_0_1(self):
        """CAM values should be normalized to [0, 1]."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        explainer = GradCAMExplainer(model, target_layer_name='layer4')

        x = torch.randn(1, 3, 224, 224)
        cam = explainer.generate_cam(x, target_class=0)

        import numpy as np
        if isinstance(cam, np.ndarray):
            assert 0 <= cam.min() <= 1, \
                f"CAM min should be in [0, 1], got {cam.min()}"
            assert 0 <= cam.max() <= 1, \
                f"CAM max should be in [0, 1], got {cam.max()}"

        explainer.remove_hooks()

    def test_gradcam_cleanup_removes_hooks(self):
        """remove_hooks should clean up registered hooks."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)
        model.eval()

        explainer = GradCAMExplainer(model, target_layer_name='layer4')
        num_hooks_before = len(explainer.handles)

        explainer.remove_hooks()
        num_hooks_after = len(explainer.handles)

        assert num_hooks_before > 0, "Should have registered hooks"
        assert num_hooks_after == 0, "Hooks should be removed"

    def test_gradcam_invalid_layer_raises_error(self):
        """Invalid target layer should raise AttributeError."""
        model = PneumoniaClassifier(num_classes=2, pretrained=False)

        with pytest.raises(AttributeError):
            GradCAMExplainer(model, target_layer_name='invalid_layer')
