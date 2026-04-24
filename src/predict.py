"""
Inference module for pneumonia detection.

Provides:
- Single image prediction
- Batch prediction
- CLI interface for running predictions

Usage:
    python src/predict.py --image_path path/to/xray.jpg --checkpoint models/best_model.pth
    python src/predict.py --image_dir path/to/images/ --checkpoint models/best_model.pth
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from PIL import Image

from src.model import PneumoniaClassifier
from src.dataset import get_transforms


def load_model(
    checkpoint_path: str,
    device: torch.device
) -> PneumoniaClassifier:
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file
        device: torch.device to load onto (cpu or cuda)

    Returns:
        PneumoniaClassifier in eval mode

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
        RuntimeError: If checkpoint can't be loaded
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Create model architecture
    model = PneumoniaClassifier(num_classes=2, pretrained=False)

    # Load weights
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint: {e}")

    # Move to device and set to evaluation mode
    model = model.to(device)
    model.eval()

    return model


def predict_single(
    model: nn.Module,
    image_path: str,
    device: torch.device,
    transform: Optional[nn.Module] = None
) -> Dict[str, any]:
    """
    Predict on a single image.

    Args:
        model: PneumoniaClassifier in eval mode
        image_path: Path to chest X-ray image file
        device: torch.device
        transform: Torchvision transform to apply. If None, uses default.

    Returns:
        Dictionary with keys:
        - 'prediction': 'NORMAL' or 'PNEUMONIA'
        - 'confidence': float in [0, 1], probability of the predicted class
        - 'probabilities': dict with 'NORMAL' and 'PNEUMONIA' probabilities

    Raises:
        FileNotFoundError: If image doesn't exist
        IOError: If image can't be read
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess image
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise IOError(f"Failed to load image {image_path}: {e}")

    # Apply transforms (default: resize, normalize)
    if transform is None:
        transform = get_transforms('test')

    image_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dim

    # Forward pass
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)

    # Extract results
    pred_class_idx = torch.argmax(logits, dim=1).item()
    pred_class = 'NORMAL' if pred_class_idx == 0 else 'PNEUMONIA'

    # Confidence: max probability
    # Note: We use the probability of the predicted class, not the raw logit
    # Softmax ensures probabilities sum to 1 and are in [0, 1]
    confidence = float(probs[0, pred_class_idx].item())

    result = {
        'prediction': pred_class,
        'confidence': confidence,
        'probabilities': {
            'NORMAL': float(probs[0, 0].item()),
            'PNEUMONIA': float(probs[0, 1].item())
        }
    }

    return result


def predict_batch(
    model: nn.Module,
    image_paths: List[str],
    device: torch.device,
    batch_size: int = 32,
    transform: Optional[nn.Module] = None
) -> List[Dict[str, any]]:
    """
    Predict on multiple images.

    Args:
        model: PneumoniaClassifier in eval mode
        image_paths: List of paths to chest X-ray images
        device: torch.device
        batch_size: Number of images to process at once. Default 32.
        transform: Torchvision transform. If None, uses default.

    Returns:
        List of prediction dictionaries (one per image)
    """
    if transform is None:
        transform = get_transforms('test')

    results = []

    # Process in batches for efficiency
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []

        # Load images
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                img_tensor = transform(img)
                batch_images.append(img_tensor)
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
                continue

        if not batch_images:
            continue

        # Stack into batch and forward
        batch_tensor = torch.stack(batch_images).to(device)

        with torch.no_grad():
            logits = model(batch_tensor)
            probs = torch.softmax(logits, dim=1)

        # Extract results
        pred_indices = torch.argmax(logits, dim=1)

        for j, (pred_idx, prob) in enumerate(zip(pred_indices, probs)):
            pred_class = 'NORMAL' if pred_idx.item() == 0 else 'PNEUMONIA'
            confidence = float(prob[pred_idx].item())

            result = {
                'prediction': pred_class,
                'confidence': confidence,
                'probabilities': {
                    'NORMAL': float(prob[0].item()),
                    'PNEUMONIA': float(prob[1].item())
                }
            }
            results.append(result)

    return results


def main():
    """CLI interface for predictions."""
    parser = argparse.ArgumentParser(description='Predict on chest X-ray images')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='models/best_model.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--image_path',
        type=str,
        default=None,
        help='Path to a single image for prediction'
    )
    parser.add_argument(
        '--image_dir',
        type=str,
        default=None,
        help='Path to directory of images for batch prediction'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for inference'
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.image_path and not args.image_dir:
        print("Error: Specify either --image_path or --image_dir")
        return

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model(args.checkpoint, device)

    # Single image prediction
    if args.image_path:
        print(f"Predicting on: {args.image_path}")
        result = predict_single(model, args.image_path, device)
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Probabilities: NORMAL={result['probabilities']['NORMAL']:.4f}, "
              f"PNEUMONIA={result['probabilities']['PNEUMONIA']:.4f}")

    # Batch prediction
    if args.image_dir:
        image_dir = Path(args.image_dir)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.jpeg')) + list(image_dir.glob('*.png'))

        if not image_files:
            print(f"No images found in {args.image_dir}")
            return

        print(f"Predicting on {len(image_files)} images from {args.image_dir}")

        image_paths = [str(f) for f in image_files]
        results = predict_batch(model, image_paths, device, batch_size=args.batch_size)

        # Print results
        for img_path, result in zip(image_paths[:len(results)], results):
            print(f"  {img_path}: {result['prediction']} ({result['confidence']:.2%})")


if __name__ == '__main__':
    main()
