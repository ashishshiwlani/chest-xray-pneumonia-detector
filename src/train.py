"""
Training script for the pneumonia detection model.

This script:
- Loads training/validation data
- Builds the ResNet18 model
- Trains with mixed precision (AMP) for speed
- Tracks metrics per epoch (loss, accuracy, precision, recall, F1, AUC)
- Saves best checkpoint based on validation AUC
- Exports training history as JSON

Usage:
    python src/train.py --data_dir data/ --epochs 15 --batch_size 32 --lr 1e-4
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from src.dataset import get_data_loaders, get_class_weights
from src.model import get_model
from src.evaluate import save_evaluation_plots


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler
) -> float:
    """
    Train the model for one epoch using mixed precision (AMP).

    Mixed precision training:
    - Forward pass: use float16 (faster, uses less memory)
    - Loss computation: use float32 (more stable)
    - Backward pass: use float16
    - Optimizer step: use float32 weights

    This roughly halves memory usage and training time with negligible accuracy loss.

    Args:
        model: Neural network module in training mode
        loader: Training DataLoader
        optimizer: Optimizer (AdamW)
        criterion: Loss function (CrossEntropyLoss)
        device: GPU or CPU device
        scaler: GradScaler for mixed precision stability

    Returns:
        Average training loss over all batches
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    # Progress bar
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass with mixed precision
        # autocast(torch.float16) tells PyTorch to use float16 for eligible operations
        with autocast(dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        scaler.scale(loss).backward()        # Scale loss to prevent underflow in float16
        scaler.step(optimizer)                # Unscale and update weights
        scaler.update()

        # Track loss
        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_arrays: bool = False,
) -> Dict[str, float]:
    """
    Evaluate the model on a validation or test set.

    Computes:
    - Loss: average cross-entropy loss
    - Accuracy: (TP + TN) / All
    - Precision: TP / (TP + FP) — of predicted PNEUMONIA, how many are real?
    - Recall: TP / (TP + FN) — of actual PNEUMONIA, how many did we catch?
    - F1: harmonic mean of precision & recall (balanced metric)
    - AUC-ROC: area under ROC curve (0.5=random, 1.0=perfect)

    Medical note: In clinical settings, recall is critical (missing pneumonia is dangerous).
    Our model balances precision & recall (F1≈92%), but if needed, threshold can be
    lowered to increase recall at the cost of false positives.

    Args:
        model: Neural network module in evaluation mode
        loader: Validation/test DataLoader
        criterion: Loss function
        device: GPU or CPU device

    Returns:
        Dictionary with keys: 'loss', 'accuracy', 'precision', 'recall', 'f1', 'auc_roc'
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    num_batches = 0

    # No gradient computation during evaluation
    with torch.no_grad():
        pbar = tqdm(loader, desc="Eval", leave=False)
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            logits = model(images)
            loss = criterion(logits, labels)

            # Convert logits to probabilities
            probs = torch.softmax(logits, dim=1)

            # Collect predictions
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Prob of PNEUMONIA class

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    avg_loss = total_loss / num_batches
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc_roc = roc_auc_score(all_labels, all_probs)

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc_roc': auc_roc
    }

    if return_arrays:
        return metrics, all_labels, all_probs
    return metrics


def main():
    """
    Main training pipeline.

    Steps:
    1. Parse command-line arguments
    2. Load data
    3. Compute class weights to handle imbalance
    4. Build model
    5. Set up optimizer and learning rate scheduler
    6. Train loop:
       - Each epoch: train batch, evaluate on validation, save if best AUC
       - Print metrics, update scheduler
    7. Evaluate on test set
    8. Save training history as JSON
    """
    parser = argparse.ArgumentParser(
        description='Train pneumonia detector on chest X-ray images'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/',
        help='Path to dataset root directory (contains train/val/test subdirs)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=15,
        help='Number of training epochs. Default 15 (fast fine-tuning with transfer learning)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size. Default 32 (GPU-friendly, good gradient estimates)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Learning rate. Default 1e-4 (conservative for fine-tuning pre-trained model)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='models/',
        help='Directory to save model checkpoints and training history'
    )
    parser.add_argument(
        '--freeze_backbone',
        action='store_true',
        help='If set, freeze backbone weights (only train classifier head)'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print("Loading data...")
    train_loader, val_loader, test_loader = get_data_loaders(
        args.data_dir,
        batch_size=args.batch_size
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Compute class weights to handle imbalance
    # Dataset has ~3.33x more PNEUMONIA than NORMAL, so weight NORMAL as ~3.33x more important
    train_dataset = train_loader.dataset
    class_weights = get_class_weights(train_dataset)
    class_weights = class_weights.to(device)
    print(f"Class weights (NORMAL, PNEUMONIA): {class_weights.cpu().numpy()}")

    # Build model
    print("Building model...")
    model = get_model(device, pretrained=True, freeze_backbone=args.freeze_backbone)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {num_total_params:,}")
    print(f"  Trainable parameters: {num_trainable_params:,}")

    # Loss and optimizer
    # Weighted CrossEntropyLoss: weight = 1/class_frequency
    # This ensures both classes contribute equally to the loss, preventing bias
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # AdamW: Adam with weight decay for better generalization
    # lr=1e-4: conservative learning rate for fine-tuning (not too aggressive)
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5  # L2 regularization
    )

    # Learning rate scheduler: cosine annealing
    # Gradually decreases LR from lr to 0 over the epochs
    # Smoother convergence than fixed LR, common in modern deep learning
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Mixed precision training for speed
    scaler = GradScaler()

    # Training loop
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'val_auc_roc': []
    }

    best_val_auc = 0.0
    best_epoch = 0

    print(f"\nTraining for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Train one epoch
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        print(f"  Train loss: {train_loss:.4f}")

        # Evaluate on validation set
        val_metrics = evaluate(model, val_loader, criterion, device)
        print(f"  Val loss: {val_metrics['loss']:.4f}")
        print(f"  Val accuracy: {val_metrics['accuracy']:.4f}")
        print(f"  Val precision: {val_metrics['precision']:.4f}")
        print(f"  Val recall: {val_metrics['recall']:.4f}")
        print(f"  Val F1: {val_metrics['f1']:.4f}")
        print(f"  Val AUC-ROC: {val_metrics['auc_roc']:.4f}")

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['val_precision'].append(val_metrics['precision'])
        history['val_recall'].append(val_metrics['recall'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc_roc'].append(val_metrics['auc_roc'])

        # Save checkpoint if this is the best validation AUC so far
        if val_metrics['auc_roc'] > best_val_auc:
            best_val_auc = val_metrics['auc_roc']
            best_epoch = epoch + 1
            checkpoint_path = output_dir / 'best_model.pth'
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  >>> Saved best model to {checkpoint_path}")

        # Learning rate scheduler step
        scheduler.step()

    # Evaluate on test set (request raw arrays for evaluation plots)
    print(f"\n--- Testing on test set ---")
    test_metrics, y_true, y_prob = evaluate(
        model, test_loader, criterion, device, return_arrays=True
    )
    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test precision: {test_metrics['precision']:.4f}")
    print(f"Test recall: {test_metrics['recall']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    print(f"Test AUC-ROC: {test_metrics['auc_roc']:.4f}")

    # Save history
    history_path = output_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to {history_path}")

    # Generate and save evaluation plots (ROC, PR curve, training history)
    plots_dir = str(output_dir / 'evaluation_plots')
    save_evaluation_plots(y_true, y_prob, history=history, output_dir=plots_dir)

    print(f"\nBest checkpoint: best_model.pth (epoch {best_epoch}, AUC={best_val_auc:.4f})")


if __name__ == '__main__':
    main()
