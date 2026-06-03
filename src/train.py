"""
train.py - Model Eğitim Döngüsü

Bu script şunları yapar:
1. Veri setini yükler ve train/val olarak böler
2. EfficientNet-B0 modelini oluşturur
3. CrossEntropyLoss + Adam optimizer ile eğitir
4. EarlyStopping ile overfitting'i önler
5. En iyi modeli ve eğitim geçmişini kaydeder

Kullanım:
    python src/train.py
"""

import os
import sys
import json
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim

# src/ klasöründen import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    get_device, get_model_path, get_output_dir,
    LEARNING_RATE, NUM_EPOCHS, EARLY_STOP_PATIENCE,
    create_idx_to_label_mapping
)
from dataset import create_data_loaders
from model import create_model, count_parameters


# ============================================================
# EarlyStopping Sınıfı
# ============================================================
class EarlyStopping:
    """
    Validation loss belirli sayıda epoch boyunca iyileşmezse
    eğitimi erken durdurur. Overfitting'i önler.

    Args:
        patience: Kaç epoch iyileşme bekleneceği
        min_delta: Minimum iyileşme miktarı
    """

    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"\n  EarlyStopping: {self.patience} epoch boyunca iyileşme olmadı.")

        return self.should_stop


# ============================================================
# Tek Epoch Eğitim
# ============================================================
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Tek bir epoch eğitim yapar, loss ve accuracy döndürür"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(train_loader)

    for batch_idx, (images, labels) in enumerate(train_loader, 1):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # İstatistikler
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Her 10 batch'te veya son batch'te ilerleme yazdır
        if batch_idx % 10 == 0 or batch_idx == num_batches:
            avg_loss = running_loss / total
            avg_acc = correct / total
            pct = 100.0 * batch_idx / num_batches
            print(f"    [Train] Batch {batch_idx}/{num_batches} ({pct:.0f}%) | Loss: {avg_loss:.4f} | Acc: {avg_acc:.2%}", flush=True)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


# ============================================================
# Validation Değerlendirme
# ============================================================
def validate(model, val_loader, criterion, device):
    """Validation seti üzerinde değerlendirme yapar"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(val_loader)

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(val_loader, 1):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if batch_idx % 10 == 0 or batch_idx == num_batches:
                avg_loss = running_loss / total
                avg_acc = correct / total
                pct = 100.0 * batch_idx / num_batches
                print(f"    [Val]   Batch {batch_idx}/{num_batches} ({pct:.0f}%) | Loss: {avg_loss:.4f} | Acc: {avg_acc:.2%}", flush=True)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


# ============================================================
# Ana Eğitim Fonksiyonu
# ============================================================
def train(dataset_dir=None, num_epochs=None, learning_rate=None, batch_size=None):
    """
    Ana eğitim fonksiyonu. Modeli eğitir ve en iyi halini kaydeder.

    Args:
        dataset_dir: Veri seti klasör yolu
        num_epochs: Epoch sayısı
        learning_rate: Öğrenme oranı
        batch_size: Batch boyutu
    """
    if num_epochs is None:
        num_epochs = NUM_EPOCHS
    if learning_rate is None:
        learning_rate = LEARNING_RATE

    print("=" * 60)
    print("  Araç Gövde Tipi Sınıflandırma - Model Eğitimi")
    print("=" * 60)

    # Cihaz seçimi
    device = get_device()

    # Veri yükleme
    print("\n  Veri seti yükleniyor...")
    train_loader, val_loader, class_to_idx, class_weights = create_data_loaders(
        dataset_dir=dataset_dir,
        batch_size=batch_size
    )

    # Model oluşturma
    print("\n  Model oluşturuluyor...")
    model = create_model()
    model = model.to(device)
    count_parameters(model)

    # Loss fonksiyonu (class weights ile dengesiz veri dengesi)
    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"\n  Class weights uygulandı (dengesiz veri dengesi)")

    # Optimizer (Adam: adaptive learning rate)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning Rate Scheduler (val_loss düşmezse lr'yi yarıya indir)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # EarlyStopping
    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE)

    # Eğitim geçmişi (grafikler için)
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rates": [],
    }

    best_val_acc = 0.0
    best_model_state = None

    # Eğitim parametrelerini yazdır
    print(f"\n  Eğitim Parametreleri:")
    print(f"   Epochs:      {num_epochs}")
    print(f"   LR:          {learning_rate}")
    print(f"   Batch Size:  {train_loader.batch_size}")
    print(f"   Optimizer:   Adam")
    print(f"   Loss:        CrossEntropyLoss")
    print(f"   EarlyStopping Patience: {EARLY_STOP_PATIENCE}")

    # -------------------------------------------------------
    # Eğitim Döngüsü
    # -------------------------------------------------------
    print(f"\n{'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>10} | {'Train Acc':>10} | {'Val Acc':>9} | {'LR':>10}")
    print("-" * 75)

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch}/{num_epochs} basliyor ---", flush=True)

        # Eğitim
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Doğrulama
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        old_lr = current_lr

        # Geçmişe kaydet
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["learning_rates"].append(current_lr)

        # Epoch bilgisi
        epoch_time = time.time() - epoch_start
        elapsed_total = time.time() - start_time
        remaining_epochs = num_epochs - epoch
        eta = epoch_time * remaining_epochs
        marker = ""

        # En iyi model kontrolü
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            marker = " * (BEST)"

        print(
            f"{epoch:>6d} | {train_loss:>11.4f} | {val_loss:>10.4f} | "
            f"{train_acc:>9.2%} | {val_acc:>8.2%} | {current_lr:>10.6f}{marker}",
            flush=True
        )
        print(
            f"    >> Epoch suresi: {epoch_time:.1f}s | "
            f"Toplam: {elapsed_total:.0f}s | "
            f"Tahmini kalan: {eta:.0f}s ({eta/60:.1f} dk) | "
            f"EarlyStopping: {early_stopping.counter}/{early_stopping.patience}",
            flush=True
        )

        # Scheduler güncelle
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != old_lr:
            print(f"    >> LR degisti: {old_lr:.6f} -> {new_lr:.6f}", flush=True)

        # EarlyStopping kontrolü
        if early_stopping(val_loss):
            print(f"\n  Egitim epoch {epoch}'de durduruldu.", flush=True)
            break

    total_time = time.time() - start_time
    print(f"\n  Toplam eğitim süresi: {total_time:.1f} saniye")
    print(f"  En iyi validation accuracy: {best_val_acc:.2%}")

    # -------------------------------------------------------
    # Modeli Kaydet
    # -------------------------------------------------------
    model_path = get_model_path()
    output_dir = get_output_dir()

    # Model + class mapping + history birlikte kaydediliyor
    idx_to_label = create_idx_to_label_mapping(class_to_idx)

    save_dict = {
        "model_state_dict": best_model_state,
        "class_to_idx": class_to_idx,
        "idx_to_label": idx_to_label,
        "best_val_acc": best_val_acc,
        "num_classes": len(class_to_idx),
    }

    torch.save(save_dict, model_path)

    from utils import get_model_size_mb
    model_size = get_model_size_mb(model_path)
    print(f"\n  Model kaydedildi: {model_path}")
    print(f"  Model boyutu: {model_size:.1f} MB")

    if model_size > 95:
        print("  [!] UYARI: Model boyutu 95 MB'yi asiyor!")
    else:
        print(f"  [OK] Model boyutu sinirin altinda (95 MB)")

    # Eğitim geçmişini JSON olarak kaydet
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Eğitim geçmişi kaydedildi: {history_path}")

    return history, class_to_idx


# ============================================================
# Script olarak çalıştırma
# ============================================================
if __name__ == "__main__":
    train()
