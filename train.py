"""Training script for the CRNN consonance/dissonance classifier."""

import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, PATIENCE,
    DATA_SYNTHETIC, DATA_PROCESSED, MODEL_DIR, BEST_MODEL_PATH, CLASS_NAMES,
)
from model import CRNN
from utils.dataset import build_dataset_from_directory, collate_fn


def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    cache_dir = os.path.join(DATA_PROCESSED, "cache_synthetic")
    dataset = build_dataset_from_directory(DATA_SYNTHETIC, cache_dir=cache_dir)
    print(f"Total samples: {len(dataset)}")

    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = CRNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    os.makedirs(MODEL_DIR, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_accs = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for track_specs, mix_spec, track_mask, labels in train_loader:
            track_specs = track_specs.to(device)
            mix_spec = mix_spec.to(device)
            track_mask = track_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(track_specs, mix_spec, track_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for track_specs, mix_spec, track_mask, labels in val_loader:
                track_specs = track_specs.to(device)
                mix_spec = mix_spec.to(device)
                track_mask = track_mask.to(device)
                labels = labels.to(device)

                outputs = model(track_specs, mix_spec, track_mask)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # --- Test evaluation ---
    model.load_state_dict(torch.load(BEST_MODEL_PATH, weights_only=True))
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for track_specs, mix_spec, track_mask, labels in test_loader:
            track_specs = track_specs.to(device)
            mix_spec = mix_spec.to(device)
            track_mask = track_mask.to(device)
            labels = labels.to(device)

            outputs = model(track_specs, mix_spec, track_mask)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n=== Test Results ===")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # --- Plot training curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label="Train Loss")
    ax1.plot(val_losses, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Loss Curves")

    ax2.plot(val_accs, label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.set_title("Validation Accuracy")

    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\nTraining curves saved to {plot_path}")


if __name__ == "__main__":
    train()
