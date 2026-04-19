"""
evaluate.py — Evaluation & Visualisation

Loads the best saved model, runs per-class accuracy, confusion matrix,
and a visual grid of satellite patches with predicted land cover labels.
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import json

from dataset import get_dataloaders, CLASSES
from model   import build_model

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "./results"
MODEL_PATH  = "./results/models/best_model.pth"

# EuroSAT RGB mean/std for denormalisation
MEAN = torch.tensor([0.3444, 0.3803, 0.4078]).view(3, 1, 1)
STD  = torch.tensor([0.2026, 0.1365, 0.1153]).view(3, 1, 1)

# Colour palette for land cover classes
CLASS_COLORS = [
    "#F4A460", "#228B22", "#90EE90", "#808080", "#A0A0A0",
    "#7CFC00", "#556B2F", "#FF6347", "#4169E1", "#00BFFF"
]


def denorm(tensor):
    return (tensor * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def compute_confusion_matrix(model, loader, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images).mean(dim=[2, 3])
            preds  = logits.argmax(1).cpu().numpy()
            for p, l in zip(preds, labels.numpy()):
                cm[l][p] += 1
    return cm


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES, fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — EuroSAT Land Cover Classification")
    plt.colorbar(im)

    # Annotate cells
    thresh = cm.max() / 2
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_sample_predictions(model, loader, n=16):
    """Show a grid of satellite patches with true vs predicted labels."""
    model.eval()
    images_shown, true_labels, pred_labels = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images_dev = images.to(DEVICE)
            logits     = model(images_dev).mean(dim=[2, 3])
            preds      = logits.argmax(1).cpu()

            for img, true, pred in zip(images, labels, preds):
                images_shown.append(img)
                true_labels.append(true.item())
                pred_labels.append(pred.item())
                if len(images_shown) >= n:
                    break
            if len(images_shown) >= n:
                break

    cols = 4
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))

    for i, ax in enumerate(axes.flat):
        img = denorm(images_shown[i])
        ax.imshow(img)
        true_cls = CLASSES[true_labels[i]]
        pred_cls = CLASSES[pred_labels[i]]
        correct  = true_labels[i] == pred_labels[i]
        color    = "#2E7D32" if correct else "#C62828"
        ax.set_title(f"True: {true_cls}\nPred: {pred_cls}", fontsize=8, color=color)
        ax.axis("off")

    plt.suptitle("Satellite Land Cover — Sample Predictions\n(Green = Correct, Red = Incorrect)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "sample_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def per_class_accuracy(cm):
    print("\n── Per-Class Accuracy ──────────────────────────")
    print(f"{'Class':<25}  {'Correct':>8}  {'Total':>7}  {'Accuracy':>9}")
    print("─" * 55)
    for i, cls in enumerate(CLASSES):
        total   = cm[i].sum()
        correct = cm[i][i]
        acc     = correct / total if total > 0 else 0
        print(f"{cls:<25}  {correct:>8}  {total:>7}  {acc*100:>8.1f}%")
    overall = np.diag(cm).sum() / cm.sum()
    print("─" * 55)
    print(f"{'Overall':.<25}  {'':>8}  {'':>7}  {overall*100:>8.1f}%")


def main():
    print(f"Device: {DEVICE}")

    # Load checkpoint
    if not os.path.exists(MODEL_PATH):
        print(f"No checkpoint found at {MODEL_PATH}. Run train.py first.")
        return

    ckpt   = torch.load(MODEL_PATH, map_location=DEVICE)
    config = ckpt["config"]
    print(f"Loaded model from epoch {ckpt['epoch']} (val_acc={ckpt['val_acc']*100:.1f}%)")

    model = build_model(config["model_type"], config["num_classes"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    _, val_loader, test_loader = get_dataloaders(
        data_root  = config["data_root"],
        batch_size = config["batch_size"],
    )

    print("\nComputing confusion matrix ...")
    cm = compute_confusion_matrix(model, test_loader, config["num_classes"])
    per_class_accuracy(cm)
    plot_confusion_matrix(cm)
    plot_sample_predictions(model, test_loader)
    print("\nAll evaluation outputs saved to results/")


if __name__ == "__main__":
    main()
