"""
evaluate.py - Model Değerlendirme, Metrikler ve Grafikler

Bu script şunları üretir:
1. Training & Validation Loss grafiği
2. Training & Validation Accuracy grafiği
3. 8x8 Normalized Confusion Matrix (heatmap)
4. Classification Report (accuracy, precision, recall, F1-score)

Kullanım:
    python src/evaluate.py
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    get_device, get_model_path, get_output_dir,
    FOLDER_NAMES, FOLDER_TO_LABEL, create_idx_to_label_mapping,
    IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
)
from dataset import create_data_loaders
from model import create_model


# ============================================================
# Eğitim Grafikleri
# ============================================================
def plot_training_curves(history, output_dir):
    """
    Training & Validation Loss ve Accuracy grafiklerini çizer.
    Proje dokümanında istenen GRAFİK ALANI 1 ve GRAFİK ALANI 2.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    # --- Grafik 1: Loss Grafiği ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history["train_loss"], 'b-o', label='Training Loss', markersize=4)
    ax.plot(epochs, history["val_loss"], 'r-o', label='Validation Loss', markersize=4)
    ax.set_title('Training & Validation Loss', fontsize=16, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    loss_path = os.path.join(output_dir, "loss_curve.png")
    fig.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Loss grafiği kaydedildi: {loss_path}")

    # --- Grafik 2: Accuracy Grafiği ---
    fig, ax = plt.subplots(figsize=(10, 6))
    train_acc_pct = [a * 100 for a in history["train_acc"]]
    val_acc_pct = [a * 100 for a in history["val_acc"]]

    ax.plot(epochs, train_acc_pct, 'b-o', label='Training Accuracy', markersize=4)
    ax.plot(epochs, val_acc_pct, 'r-o', label='Validation Accuracy', markersize=4)
    ax.set_title('Training & Validation Accuracy', fontsize=16, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    acc_path = os.path.join(output_dir, "accuracy_curve.png")
    fig.savefig(acc_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Accuracy grafiği kaydedildi: {acc_path}")


# ============================================================
# Confusion Matrix
# ============================================================
def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """
    8x8 Normalized Confusion Matrix çizer (heatmap).
    Proje dokümanında istenen GRAFİK ALANI 3.
    """
    cm = confusion_matrix(y_true, y_pred)

    # Normalize et (her satırın toplamına böl)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.5
    )

    ax.set_title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen Sınıf', fontsize=12)
    ax.set_ylabel('Gerçek Sınıf', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Confusion matrix kaydedildi: {cm_path}")


# ============================================================
# Model Değerlendirme
# ============================================================
def evaluate(dataset_dir=None):
    """
    Kaydedilmiş modeli yükleyerek validation seti üzerinde
    tüm metrikleri hesaplar ve grafikleri oluşturur.
    """
    print("=" * 60)
    print("  Model Değerlendirme")
    print("=" * 60)

    device = get_device()
    output_dir = get_output_dir()
    model_path = get_model_path()

    # Model yükle
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_label = checkpoint["idx_to_label"]

    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"  Model yüklendi: {model_path}")
    print(f"  Kayıtlı val accuracy: {checkpoint.get('best_val_acc', 'N/A'):.2%}")

    # Veri yükle
    _, val_loader, _, _ = create_data_loaders(dataset_dir=dataset_dir)

    # Tahminleri topla
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # idx → class name mapping
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in sorted(idx_to_class.keys())]

    # -------------------------------------------------------
    # Classification Report
    # -------------------------------------------------------
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0
    )

    print(f"\n  Classification Report:\n")
    print(report)

    # Dosyaya kaydet
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
        f.write(f"\nOverall Accuracy: {accuracy_score(all_labels, all_preds):.4f}\n")
        f.write(f"Macro F1-Score: {f1_score(all_labels, all_preds, average='macro', zero_division=0):.4f}\n")
        f.write(f"Weighted F1-Score: {f1_score(all_labels, all_preds, average='weighted', zero_division=0):.4f}\n")
    print(f"  Rapor kaydedildi: {report_path}")

    # -------------------------------------------------------
    # Grafikleri oluştur
    # -------------------------------------------------------
    # Eğitim geçmişini yükle
    history_path = os.path.join(output_dir, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            history = json.load(f)
        plot_training_curves(history, output_dir)
    else:
        print("  [!] training_history.json bulunamadi, egitim grafikleri atlaniyor.")

    # Confusion Matrix
    plot_confusion_matrix(all_labels, all_preds, class_names, output_dir)

    # Özet
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    print(f"\n  Sonuç Özeti:")
    print(f"   Accuracy:         {acc:.4f} ({acc:.2%})")
    print(f"   F1-Score (macro): {f1_macro:.4f}")
    print(f"   F1-Score (weighted): {f1_weighted:.4f}")

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


# ============================================================
# Script olarak çalıştırma
# ============================================================
if __name__ == "__main__":
    evaluate()
