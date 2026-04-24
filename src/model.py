"""
PyTorch model definition for chest X-ray pneumonia classification.

This module provides a fine-tunable ResNet18-based classifier:
- Pre-trained backbone: Leverages ImageNet features for fast convergence
- Flexible head: Configurable final classification layer
- Training options: Option to freeze backbone for efficient fine-tuning
"""

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights


class PneumoniaClassifier(nn.Module):
    """
    ResNet18-based binary classifier for pneumonia detection in chest X-rays.

    Architecture:
        - Backbone: ResNet18 (18 convolutional layers with residual connections)
                    Pre-trained on ImageNet to extract general visual features
        - Head: Linear(512 -> num_classes) for binary classification

    Why ResNet18?
    - Good speed/accuracy trade-off: Fast inference on CPUs/mobile
    - Pre-trained weights: Trained on 1.2M ImageNet images, transfers well to medical domain
    - Industry standard: Widely understood, good for interviews
    - Compact: Only ~11M parameters, fits on consumer GPUs

    Transfer Learning Strategy:
    - Use ImageNet weights as initialization (not random)
    - Optionally freeze early layers (they learn general features: edges, colors, textures)
    - Only train the final block + classification head (avoid overfitting on limited medical data)
    - Fast training: 15 epochs instead of 50+ from scratch

    Attributes:
        backbone (ResNet18): Feature extractor (first 18 conv layers)
        classifier (nn.Linear): Binary classification head (512 -> 2)
    """

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ) -> None:
        """
        Initialize the pneumonia classifier.

        Args:
            num_classes: Number of output classes. Default is 2 (NORMAL, PNEUMONIA).
            pretrained: If True, load ImageNet pre-trained weights.
                       Pre-trained weights are crucial for transfer learning.
                       Default is True.
            freeze_backbone: If True, freeze all layers except the final FC layer.
                           Faster fine-tuning, but less adaption to medical domain.
                           Default is False (fine-tune all layers).

        Raises:
            ValueError: If num_classes != 2 (only binary classification supported)
        """
        super().__init__()

        if num_classes != 2:
            raise ValueError(
                f"This model is designed for binary classification (num_classes=2), "
                f"got num_classes={num_classes}"
            )

        # Load pre-trained ResNet18
        # weights=ResNet18_Weights.IMAGENET1K_V1 loads the official torchvision checkpoint
        # trained on ImageNet (1,000 classes). We'll discard the final FC layer and train
        # a new one for our 2-class task.
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet18 = models.resnet18(weights=weights)

        # Remove the original classification head (1000-way ImageNet classifier)
        # We'll replace it with our own 2-way classifier
        self.backbone = nn.Sequential(*list(resnet18.children())[:-1])

        # Freeze backbone if requested
        # Why freeze? The first layers learn universal features (edges, textures)
        # that don't need to change for medical images. Freezing:
        # - Reduces memory usage during backprop (~50%)
        # - Reduces computation (fewer gradient updates)
        # - Improves generalization (prevents overfitting on small medical dataset)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # New classification head for our task
        # ResNet18's final layer outputs 512-dimensional feature vectors
        # (after global average pooling from the backbone)
        # We train a simple Linear layer: 512 -> 2 (NORMAL or PNEUMONIA)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: extract features and classify.

        Args:
            x: Input batch of chest X-ray images.
               Expected shape: (batch_size, 3, 224, 224)
               Values: normalized with ImageNet mean/std ([-3, 3] range)

        Returns:
            torch.Tensor of shape (batch_size, 2) containing logits (unnormalized scores)
            for each class. Higher value = higher predicted probability for that class.
            Note: These are NOT probabilities (not softmaxed). Use torch.softmax()
            during inference to convert to probabilities.

        Example:
            >>> model = PneumoniaClassifier()
            >>> x = torch.randn(4, 3, 224, 224)  # Batch of 4 images
            >>> logits = model(x)  # Shape: (4, 2)
            >>> probs = torch.softmax(logits, dim=1)  # Probabilities: (4, 2)
        """
        # Extract features using the backbone
        # backbone returns (batch_size, 512, 1, 1) after global avg pooling
        features = self.backbone(x)

        # Flatten to (batch_size, 512)
        features = torch.flatten(features, 1)

        # Classify: linear projection to 2-class logits
        logits = self.classifier(features)

        return logits


def get_model(
    device: torch.device,
    pretrained: bool = True,
    freeze_backbone: bool = False
) -> PneumoniaClassifier:
    """
    Convenience function to instantiate and prepare the model.

    Args:
        device: torch.device to move the model to (torch.device('cpu') or ('cuda'))
        pretrained: Whether to use ImageNet pre-trained weights. Default is True.
        freeze_backbone: Whether to freeze the backbone. Default is False.

    Returns:
        PneumoniaClassifier instance moved to the specified device, in train mode.

    Example:
        >>> device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        >>> model = get_model(device, pretrained=True, freeze_backbone=False)
        >>> model.train()  # Set to training mode (already done by default)
    """
    model = PneumoniaClassifier(
        num_classes=2,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )

    # Move to device (GPU or CPU)
    model = model.to(device)

    return model
