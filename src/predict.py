"""
predict.py - Tek Görsel Tahmin Fonksiyonu

Bu modül hem Streamlit arayüzü hem de PredictionScript tarafından
kullanılabilecek ortak tahmin fonksiyonlarını içerir.

Kullanım:
    python src/predict.py --image path/to/car.jpg
"""

import os
import sys
import time
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    get_device, get_model_path,
    IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    FOLDER_NAMES, FOLDER_TO_LABEL, LABEL_TO_FOLDER, CLASS_NAMES_TR
)
from model import create_model


# ============================================================
# Görsel Ön İşleme
# ============================================================
def get_inference_transforms():
    """Tahmin için transform pipeline (augmentation yok)"""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ============================================================
# Model Yükleme
# ============================================================
def load_model(model_path=None, device=None):
    """
    Kaydedilmiş modeli yükler.

    Returns:
        model: Yüklenmiş model (eval modunda)
        idx_to_label: Model çıktı indeksi → proje etiketi (1-8)
        class_to_idx: Sınıf adı → model indeksi
        device: Kullanılan cihaz
    """
    if model_path is None:
        model_path = get_model_path()
    if device is None:
        device = get_device()

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    idx_to_label = checkpoint["idx_to_label"]
    class_to_idx = checkpoint["class_to_idx"]

    return model, idx_to_label, class_to_idx, device


# ============================================================
# Tek Görsel Tahmin
# ============================================================
def predict_single(image_path, model=None, idx_to_label=None, device=None):
    """
    Tek bir görsel dosyasını sınıflandırır.

    Args:
        image_path: Görsel dosya yolu
        model: Yüklenmiş model (None ise otomatik yüklenir)
        idx_to_label: Index → label mapping
        device: Cihaz

    Returns:
        dict: {
            "predicted_label": 3,         # Proje etiketi (1-8)
            "predicted_class": "STATION_WAGON",  # Sınıf adı
            "predicted_class_tr": "STATION WAGON",  # Türkçe sınıf adı
            "confidence": 0.92,           # Güven skoru
            "probabilities": {...},       # Tüm sınıfların olasılıkları
            "inference_time": 0.15,       # Tahmin süresi (saniye)
        }
    """
    # Model yüklenmemişse yükle
    if model is None:
        model, idx_to_label, _, device = load_model()

    # Görseli yükle ve ön işle
    transform = get_inference_transforms()
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)  # batch dim ekle

    # Tahmin
    start_time = time.time()

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]  # softmax ile olasılıklara çevir

    inference_time = time.time() - start_time

    # En yüksek olasılıklı sınıf
    confidence, predicted_idx = torch.max(probabilities, 0)
    predicted_idx = predicted_idx.item()
    confidence = confidence.item()

    # Proje etiketine dönüştür
    predicted_label = idx_to_label[predicted_idx]
    predicted_class = LABEL_TO_FOLDER[predicted_label]
    predicted_class_tr = CLASS_NAMES_TR[predicted_label]

    # Tüm sınıflar için olasılıklar
    all_probs = {}
    for idx, prob in enumerate(probabilities):
        label = idx_to_label[idx]
        class_name = LABEL_TO_FOLDER[label]
        all_probs[class_name] = prob.item()

    return {
        "predicted_label": predicted_label,
        "predicted_class": predicted_class,
        "predicted_class_tr": predicted_class_tr,
        "confidence": confidence,
        "probabilities": all_probs,
        "inference_time": inference_time,
    }


def predict_from_pil(pil_image, model, idx_to_label, device):
    """
    PIL Image nesnesinden tahmin yapar (Streamlit için).

    Args:
        pil_image: PIL.Image nesnesi
        model: Yüklenmiş model
        idx_to_label: Index → label mapping
        device: Cihaz

    Returns:
        dict: predict_single ile aynı formatta sonuç
    """
    transform = get_inference_transforms()
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    start_time = time.time()

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    inference_time = time.time() - start_time

    confidence, predicted_idx = torch.max(probabilities, 0)
    predicted_idx = predicted_idx.item()
    confidence = confidence.item()

    predicted_label = idx_to_label[predicted_idx]
    predicted_class = LABEL_TO_FOLDER[predicted_label]
    predicted_class_tr = CLASS_NAMES_TR[predicted_label]

    all_probs = {}
    for idx, prob in enumerate(probabilities):
        label = idx_to_label[idx]
        class_name = LABEL_TO_FOLDER[label]
        all_probs[class_name] = prob.item()

    return {
        "predicted_label": predicted_label,
        "predicted_class": predicted_class,
        "predicted_class_tr": predicted_class_tr,
        "confidence": confidence,
        "probabilities": all_probs,
        "inference_time": inference_time,
    }


# ============================================================
# Script olarak çalıştırma
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Araç görseli sınıflandırma")
    parser.add_argument("--image", type=str, required=True, help="Görsel dosya yolu")
    args = parser.parse_args()

    result = predict_single(args.image)

    print(f"\n  Tahmin Sonucu:")
    print(f"   Sınıf:   {result['predicted_class_tr']}")
    print(f"   Etiket:  {result['predicted_label']}")
    print(f"   Güven:   {result['confidence']:.2%}")
    print(f"   Süre:    {result['inference_time']:.3f} saniye")

    print(f"\n  Tüm Olasılıklar:")
    for cls, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
        bar = "#" * int(prob * 40)
        print(f"   {cls:20s}: {prob:.4f} {bar}")
