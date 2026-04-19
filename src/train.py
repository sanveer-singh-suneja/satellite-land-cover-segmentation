"""
train.py — Training Pipeline for Satellite Land Cover Classification

Trains U-Net (pretrained or from scratch) on EuroSAT dataset.
Saves best model checkpoint and training curves to results/.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import json
import time

from dataset import get_dataloaders, CLASSES
from model   import build_model

# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    "data_root"  : "./data/EuroSAT",
    "image_size" : 64,
    "batch_size" : 64,
    "epochs"     : 15,
    "lr"         : 1e-3,
    "weight_decay": 1e-4,
    "model_type" : "pretrained",   # 'pretrained' or 'scratch'
    "num_classes": 10,
    "results_dir": "./results",
    "model_dir"  : "./results/models",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for d in [CONFIG["results_dir"], CONFIG["model_dir"]]:
    os.makedirs(d, exist_ok=True)


# ── Metrics ───────────────────────────────────────────────────────────────────
def accuracy(outputs, labels):
    _, predicted = outputs.max(1)
    return predicted.eq(labels).float().mean().item()


# ── Training loop ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # U-Net outputs [B, C, H, W] — for classification we use global avg pooling
        optimizer.zero_grad()
        logits = model(images)                       # [B, num_classes, H, W]
        logits = logits.mean(dim=[2, 3])             # [B, num_classes] — global avg pool

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc  += accuracy(logits, labels)

    return total_loss / len(loader), total_acc / len(loader)


def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images).mean(dim=[2, 3])
            loss   = criterion(logits, labels)
            total_loss += loss.item()
            total_acc  += accuracy(logits, labels)

    return total_loss / len(loader), total_acc / len(loader)


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_training_curves(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train", color="#2E4057")
    ax1.plot(epochs, history["val_loss"],   label="Val",   color="#E63946", linestyle="--")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=0.4)

    ax2.plot(epochs, history["train_acc"], label="Train", color="#2E4057")
    ax2.plot(epochs, history["val_acc"],   label="Val",   color="#E63946", linestyle="--")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.4)

    plt.suptitle("U-Net Training — EuroSAT Satellite Land Cover", fontsize=13)
    plt.tight_layout()
    path = os.path.join(CONFIG["results_dir"], "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Device : {DEVICE}")
    print(f"Model  : {CONFIG['model_type']}")
    print(f"Epochs : {CONFIG['epochs']}")
    print()

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        data_root  = CONFIG["data_root"],
        image_size = CONFIG["image_size"],
        batch_size = CONFIG["batch_size"],
    )

    # Model
    model     = build_model(CONFIG["model_type"], CONFIG["num_classes"]).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

    history   = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc  = 0.0

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc = eval_epoch(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(f"Epoch {epoch:02d}/{CONFIG['epochs']}  "
              f"| Train Loss: {tr_loss:.4f}  Acc: {tr_acc*100:.1f}%  "
              f"| Val Loss: {vl_loss:.4f}  Acc: {vl_acc*100:.1f}%  "
              f"| {elapsed:.0f}s")

        # Save best checkpoint
        if vl_acc > best_acc:
            best_acc = vl_acc
            path = os.path.join(CONFIG["model_dir"], "best_model.pth")
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_acc": vl_acc, "config": CONFIG}, path)
            print(f"  ✓ New best model saved (val_acc={vl_acc*100:.1f}%)")

    # Final test evaluation
    print("\nLoading best model for test evaluation ...")
    ckpt = torch.load(os.path.join(CONFIG["model_dir"], "best_model.pth"), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_acc = eval_epoch(model, test_loader, criterion)
    print(f"Test Accuracy: {test_acc*100:.2f}%")

    # Save history + plots
    with open(os.path.join(CONFIG["results_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    plot_training_curves(history)
    print("\nDone. Check results/ folder.")


if __name__ == "__main__":
    main()
