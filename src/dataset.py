"""
dataset.py - Veri seti yükleme, augmentation ve DataLoader oluşturma

Bu modül şunları sağlar:
- Eğitim verisi için data augmentation pipeline
- Doğrulama verisi için basit transform pipeline
- ImageFolder ile veri yükleme
- Train/Validation ayrımı (%80/%20)
- Sınıf dağılımı raporu
"""

import os
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms
from PIL import Image
from collections import Counter

from utils import (
    IMG_SIZE, BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    FOLDER_NAMES, get_dataset_dir
)


# ============================================================
# Transform Pipeline'ları
# ============================================================
def get_train_transforms():
    """
    Eğitim verisi için augmentation pipeline.
    Augmentation sayesinde model farklı açı, ışık ve kırpma
    koşullarında genelleme yapabilir (ezber yapmaz).
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms():
    """
    Doğrulama/test verisi için transform pipeline.
    Augmentation yok — sadece boyutlandırma ve normalizasyon.
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ============================================================
# Özel Dataset Sınıfı (Farklı Transform Desteği)
# ============================================================
class TransformSubset(Dataset):
    """
    Bir ImageFolder veri setinin alt kümesine özel transform uygular.
    Train ve validation setlerine farklı augmentation uygulanabilir.
    """

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        img_path, label = self.dataset.samples[actual_idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.indices)


# ============================================================
# Veri Yükleme ve DataLoader Oluşturma
# ============================================================
def create_data_loaders(dataset_dir=None, batch_size=None, val_split=0.2, num_workers=0):
    """
    Train ve validation DataLoader'larını oluşturur.

    Args:
        dataset_dir: Veri seti klasör yolu (varsayılan: project/dataset/)
        batch_size: Batch boyutu (varsayılan: 32)
        val_split: Validation oranı (varsayılan: %20)
        num_workers: DataLoader worker sayısı (Windows'ta 0 önerilir)

    Returns:
        train_loader: Eğitim DataLoader'ı
        val_loader: Doğrulama DataLoader'ı
        class_to_idx: Sınıf adı → indeks sözlüğü
        class_weights: Sınıf ağırlıkları (dengesiz veri dengesi için)
    """
    if batch_size is None:
        batch_size = BATCH_SIZE

    if dataset_dir is None:
        dataset_dir = get_dataset_dir()

    # Klasör kontrolü
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(
            f"Veri seti klasörü bulunamadı: {dataset_dir}\n"
            f"Lütfen aşağıdaki klasörleri oluşturup görselleri ekleyin:\n"
            + "\n".join([f"  {dataset_dir}/{name}/" for name in FOLDER_NAMES])
        )

    # Mevcut alt klasörleri kontrol et
    existing = [f for f in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, f))]
    missing = [name for name in FOLDER_NAMES if name not in existing]
    if missing:
        print(f"  [!] Eksik sinif klasorleri: {missing}")

    # ImageFolder ile tüm veri setini yükle
    full_dataset = datasets.ImageFolder(dataset_dir)

    # Sınıf dağılımını göster
    print_class_distribution(full_dataset)

    # Sınıf ağırlıklarını hesapla (dengesiz veri dengesi)
    class_weights = compute_class_weights(full_dataset)

    # Train/Validation ayrımı (seed=42 ile tekrarlanabilir)
    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    generator = torch.Generator().manual_seed(42)
    all_indices = torch.randperm(total_size, generator=generator).tolist()
    train_indices = all_indices[:train_size]
    val_indices = all_indices[train_size:]

    # Ayrı transform'larla dataset oluştur
    train_dataset = TransformSubset(full_dataset, train_indices, get_train_transforms())
    val_dataset = TransformSubset(full_dataset, val_indices, get_val_transforms())

    print(f"\n  Veri seti bölünmesi:")
    print(f"   Eğitim:    {len(train_dataset)} görsel")
    print(f"   Doğrulama: {len(val_dataset)} görsel")
    print(f"   Toplam:    {total_size} görsel")

    # DataLoader oluştur
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, full_dataset.class_to_idx, class_weights


# ============================================================
# Sınıf Dağılımı Raporu
# ============================================================
def print_class_distribution(dataset):
    """Sınıf dağılımını ekrana yazdırır ve dengesizlik uyarısı verir"""
    class_counts = Counter([label for _, label in dataset.samples])
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    print("\n  Sınıf Dağılımı:")
    print("  " + "-" * 40)

    for idx in sorted(class_counts.keys()):
        class_name = idx_to_class[idx]
        count = class_counts[idx]
        bar = "#" * (count // 20)
        print(f"   {class_name:20s} : {count:5d} {bar}")

    print("  " + "-" * 40)
    print(f"   {'TOPLAM':20s} : {sum(class_counts.values()):5d}")

    # Dengesizlik uyarısı
    min_count = min(class_counts.values())
    max_count = max(class_counts.values())

    if max_count > 3 * min_count:
        print(f"\n   [!] UYARI: Siniflar arasinda ciddi dengesizlik!")
        print(f"   En az: {min_count}, En çok: {max_count}")
        print(f"   Dengesiz veri modelin performansını olumsuz etkileyebilir.")
        print(f"   → Class weights ile dengeleme uygulanacak.")


# ============================================================
# Sınıf Ağırlıkları Hesaplama (Dengesiz Veri Dengesi)
# ============================================================
def compute_class_weights(dataset):
    """
    Sınıf ağırlıklarını inverse frequency yöntemiyle hesaplar.

    Az temsil edilen sınıflar daha yüksek ağırlık alır, böylece
    CrossEntropyLoss bu sınıflardaki hatalara daha fazla ceza verir.

    Formül: weight_i = total_samples / (num_classes * count_i)

    Returns:
        torch.Tensor: Her sınıf için ağırlık değeri
    """
    class_counts = Counter([label for _, label in dataset.samples])
    total = sum(class_counts.values())
    num_classes = len(class_counts)

    weights = []
    for idx in sorted(class_counts.keys()):
        count = class_counts[idx]
        w = total / (num_classes * count)
        weights.append(w)

    weights_tensor = torch.FloatTensor(weights)

    print(f"\n  Sınıf Ağırlıkları (Class Weights):")
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    for idx in sorted(class_counts.keys()):
        class_name = idx_to_class[idx]
        print(f"   {class_name:20s} : {weights[idx]:.4f}")

    return weights_tensor
