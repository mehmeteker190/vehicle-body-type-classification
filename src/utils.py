"""
utils.py - Yardımcı fonksiyonlar ve sabitler
Araç Gövde Tipi Sınıflandırma Projesi
"""

import os
import torch

# ============================================================
# Sınıf Tanımları (Proje dokümanındaki sıralama 1-8)
# ============================================================
CLASS_NAMES_TR = {
    1: "SUV",
    2: "VAN",
    3: "STATION WAGON",
    4: "MİCRO",
    5: "AÇIK TEKERLEKLİ (F1 ARAÇLARI)",
    6: "SEDAN",
    7: "HATCHBACK",
    8: "PICK UP",
}

# Klasör adları (İngilizce, özel karakter yok)
FOLDER_NAMES = [
    "SUV",           # → Proje etiketi 1
    "VAN",           # → Proje etiketi 2
    "STATION_WAGON", # → Proje etiketi 3
    "MICRO",         # → Proje etiketi 4
    "OPEN_WHEEL",    # → Proje etiketi 5
    "SEDAN",         # → Proje etiketi 6
    "HATCHBACK",     # → Proje etiketi 7
    "PICK_UP",       # → Proje etiketi 8
]

# Klasör adı → Proje etiket numarası (1-8)
FOLDER_TO_LABEL = {name: idx + 1 for idx, name in enumerate(FOLDER_NAMES)}

# Proje etiket numarası (1-8) → Klasör adı
LABEL_TO_FOLDER = {v: k for k, v in FOLDER_TO_LABEL.items()}

# ============================================================
# Model ve Eğitim Sabitleri
# ============================================================
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 8
LEARNING_RATE = 0.0001
NUM_EPOCHS = 30
EARLY_STOP_PATIENCE = 10
DROPOUT_RATE = 0.3

# ImageNet normalizasyon değerleri
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# Dosya Yolları
# ============================================================
def get_project_root():
    """Proje kök dizinini döndürür (src/ klasörünün bir üstü)"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_dataset_dir():
    """dataset/ klasör yolunu döndürür"""
    return os.path.join(get_project_root(), "dataset")

def get_output_dir():
    """outputs/ klasör yolunu döndürür, yoksa oluşturur"""
    output_dir = os.path.join(get_project_root(), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def get_model_path():
    """En iyi model dosyasının yolunu döndürür"""
    return os.path.join(get_output_dir(), "best_model.pth")

# ============================================================
# Cihaz Seçimi
# ============================================================
def get_device():
    """Mevcut en iyi cihazı döndürür (GPU varsa GPU, yoksa CPU)"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU kullanılıyor: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CPU kullanılıyor")
    return device

# ============================================================
# ImageFolder Index ↔ Proje Etiketi Dönüşümü
# ============================================================
def create_idx_to_label_mapping(class_to_idx):
    """
    ImageFolder'ın class_to_idx sözlüğünü alır,
    model çıktı indeksi → proje etiketi (1-8) mapping'i döndürür.

    ImageFolder sınıfları alfabetik sıralar (HATCHBACK=0, MICRO=1, ...),
    ama proje dokümanı farklı sıralama istiyor (SUV=1, VAN=2, ...).
    Bu fonksiyon bu dönüşümü yapar.

    Args:
        class_to_idx: ImageFolder.class_to_idx
    Returns:
        dict: {model_output_idx: project_label_1_to_8}
    """
    idx_to_label = {}
    for folder_name, model_idx in class_to_idx.items():
        if folder_name in FOLDER_TO_LABEL:
            project_label = FOLDER_TO_LABEL[folder_name]
            idx_to_label[model_idx] = project_label
    return idx_to_label


def get_model_size_mb(model_path):
    """Model dosyasının boyutunu MB cinsinden döndürür"""
    if not os.path.exists(model_path):
        return 0.0
    size_bytes = os.path.getsize(model_path)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb
