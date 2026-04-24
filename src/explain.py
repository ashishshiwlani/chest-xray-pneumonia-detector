"""
Grad-CAM explainability module for pneumonia detection.

Grad-CAM (Gradient-weighted Class Activation Mapping) visualizes which image
regions influenced the model's prediction.

How it works:
1. Forward pass: capture intermediate activations from a target layer (e.g., layer4)
2. Backward pass: compute gradients of the prediction score w.r.t. those activations
3. Weight activations: multiply by gradients (higher gradient = more important)
4. Aggregate: weighted sum across spatial dimensions
5. Normalize: rescale to [0, 1] and upsample to original image size
6. Visualize: overlay as a heatmap on the original image

Interpretation:
- Red/hot regions: High importance for the model's decision
- Blue/cool regions: Low importance
- Combined with the prediction: Sanity check that the model attends to relevant anatomy

References:
- Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization
  Selvaraju et al., ICCV 2017, https://arxiv.org/abs/1610.02055
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image


class GradCAMExplainer:
    """
    Generate Grad-CAM heatmaps to explain model predictions.

    Attributes:
        model (nn.Module): The classification model
        target_layer (nn.Module): The layer to visualize activations from
        target_layer_name (str): Name of the target layer
        activations (torch.Tensor): Captured activations during forward pass
        gradients (torch.Tensor): Captured gradients during backward pass
        handles (list): Hook handles for cleanup
    """

    def __init__(self, model: nn.Module, target_layer_name: str = 'layer4') -> None:
        """
        Initialize Grad-CAM explainer.

        Args:
            model: Trained neural network
            target_layer_name: Name of layer to visualize. Default 'layer4'.
                             ResNet18 layers: layer1, layer2, layer3, layer4
                             layer4 is good: high semantic content, reasonable spatial resolution

        Raises:
            AttributeError: If target_layer_name doesn't exist in model
        """
        self.model = model
        self.target_layer_name = target_layer_name
        self.handles = []

        # Get the target layer from the backbone
        # For PneumoniaClassifier, the backbone is a ResNet with named layers
        if hasattr(model, 'backbone'):
            # Our PneumoniaClassifier wraps ResNet in .backbone
            self.target_layer = None
            for name, module in model.backbone.named_modules():
                if name == target_layer_name:
                    self.target_layer = module
                    break
            if self.target_layer is None:
                raise AttributeError(
                    f"Layer '{target_layer_name}' not found in model.backbone"
                )
        else:
            raise AttributeError("Model must have a 'backbone' attribute")

        # Storage for activations and gradients
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            # Capture activations during forward pass
            # output shape: (batch_size, channels, height, width)
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            # Capture gradients during backward pass
            # grad_output[0] shape: (batch_size, channels, height, width)
            self.gradients = grad_output[0].detach()

        # Register hooks
        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)

        self.handles = [h1, h2]

    def generate_cam(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for an image.

        Algorithm:
        1. Forward: get activations from target layer and predictions
        2. Backward: compute gradient of prediction score w.r.t. activations
        3. Weight: average gradients across spatial dims (height, width)
        4. Aggregate: weighted sum of activation maps
        5. ReLU: keep only positive contributions (suppress negative importance)
        6. Normalize: scale to [0, 1]
        7. Upsample: resize to 224x224 to match image size

        Args:
            image_tensor: Input batch, shape (batch_size, 3, 224, 224)
            target_class: Class to generate CAM for. If None, use predicted class.
                         0 = NORMAL, 1 = PNEUMONIA

        Returns:
            Numpy array of shape (224, 224) in range [0, 1]
            Each pixel: importance of that region for the prediction

        Raises:
            RuntimeError: If activations not captured (model not called)
        """
        batch_size = image_tensor.shape[0]

        # Forward pass
        self.model.eval()
        with torch.enable_grad():  # Need gradients for CAM
            logits = self.model(image_tensor)

        # Determine target class
        if target_class is None:
            # Use the predicted class
            target_class = torch.argmax(logits, dim=1)[0].item()

        if self.activations is None:
            raise RuntimeError("No activations captured. Model may not have been called.")

        # Backward pass: compute gradients of target class score w.r.t. activations
        score = logits[:, target_class]
        self.model.zero_grad()

        # Sum scores for all samples in batch
        score_sum = score.sum()
        score_sum.backward(retain_graph=True)

        if self.gradients is None:
            raise RuntimeError("No gradients captured.")

        # Weights: average gradient across spatial dimensions (H, W)
        # Shape: (batch_size, channels, H, W) -> (batch_size, channels)
        weights = self.gradients.mean(dim=(2, 3))  # Mean over H and W

        # Generate CAM: weighted sum of activation maps
        # weights: (batch_size, channels, 1, 1)
        # activations: (batch_size, channels, H, W)
        # cam: (batch_size, 1, H, W)
        weights = weights.unsqueeze(-1).unsqueeze(-1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        # ReLU: suppress negative activations (they shouldn't contribute to explanation)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)  # Add epsilon to avoid division by zero

        # Upsample to image size (224x224)
        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode='bilinear',
            align_corners=False
        )

        # Return CAM for first sample in batch
        cam_np = cam[0, 0].cpu().numpy()

        return cam_np

    def overlay_cam_on_image(
        self,
        original_image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay a Grad-CAM heatmap on the original image.

        Args:
            original_image: Original image, shape (H, W, 3), uint8, RGB
            cam: Grad-CAM heatmap, shape (H, W), float in [0, 1]
            alpha: Transparency of heatmap overlay. Default 0.4 (40% heatmap, 60% image)
            colormap: OpenCV colormap constant. Default cv2.COLORMAP_JET (red=hot, blue=cold)

        Returns:
            Overlaid image, shape (H, W, 3), uint8, BGR
            (Note: BGR because OpenCV uses BGR, but can be converted to RGB if needed)
        """
        # Normalize CAM to [0, 255] for colormap
        cam_uint8 = (cam * 255).astype(np.uint8)

        # Apply colormap
        heatmap = cv2.applyColorMap(cam_uint8, colormap)

        # Convert original image to BGR if it's RGB (OpenCV uses BGR)
        # Assume input is RGB, convert to BGR for blending
        original_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)

        # Blend: overlay heatmap on image
        overlaid = cv2.addWeighted(original_bgr, 1 - alpha, heatmap, alpha, 0)

        return overlaid

    def explain_and_save(
        self,
        image_path: str,
        output_path: str,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full pipeline: load image, generate CAM, overlay, save.

        Args:
            image_path: Path to input X-ray image
            output_path: Path to save the overlaid image
            target_class: Class to explain (0=NORMAL, 1=PNEUMONIA). If None, use predicted.

        Returns:
            Tuple of (original_image, overlaid_image) as numpy arrays

        Raises:
            FileNotFoundError: If input image doesn't exist
            IOError: If image can't be read or saved
        """
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            raise IOError(f"Failed to load image {image_path}: {e}")

        image_np = np.array(image)

        # Prepare tensor (apply normalization)
        from src.dataset import get_transforms
        transform = get_transforms('test')
        image_tensor = transform(image).unsqueeze(0)

        # Move to same device as model
        device = next(self.model.parameters()).device
        image_tensor = image_tensor.to(device)

        # Generate CAM
        cam = self.generate_cam(image_tensor, target_class=target_class)

        # Overlay
        overlaid = self.overlay_cam_on_image(image_np, cam)

        # Convert BGR back to RGB for saving
        overlaid_rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)

        # Save
        try:
            result_image = Image.fromarray(overlaid_rgb)
            result_image.save(output_path)
        except Exception as e:
            raise IOError(f"Failed to save image to {output_path}: {e}")

        return image_np, overlaid_rgb

    def remove_hooks(self) -> None:
        """Remove registered hooks to clean up."""
        for handle in self.handles:
            handle.remove()
        self.handles = []


def generate_explanation(
    model: nn.Module,
    image_path: str,
    output_path: str,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to generate and save Grad-CAM explanation.

    Args:
        model: Trained PneumoniaClassifier
        image_path: Path to input X-ray image
        output_path: Path to save overlaid image
        device: torch.device

    Returns:
        Tuple of (original_image, overlaid_image) as numpy arrays
    """
    explainer = GradCAMExplainer(model, target_layer_name='layer4')

    try:
        original, overlaid = explainer.explain_and_save(image_path, output_path)
    finally:
        explainer.remove_hooks()

    return original, overlaid
