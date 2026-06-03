"""
model.py - EfficientNet-B0 Model Mimarisi (Transfer Learning)

Transfer Learning Nedir?
- ImageNet (1.4 milyon görsel, 1000 sınıf) ile önceden eğitilmiş bir model alınır
- Bu modelin öğrendiği genel özellikler (kenarlar, şekiller, dokular) korunur
- Sadece son sınıflandırma katmanı 8 araç sınıfına göre değiştirilir
- Böylece az veri ile bile yüksek doğruluk elde edilir

Neden EfficientNet-B0?
- Küçük model boyutu (~20MB, 95MB sınırının altında)
- ImageNet'te yüksek doğruluk (77.1% top-1)
- Hızlı inference süresi
- Compound scaling ile verimli mimari
"""

import torch
import torch.nn as nn
from torchvision import models

from utils import NUM_CLASSES, DROPOUT_RATE


def create_model(num_classes=None, dropout_rate=None, pretrained=True):
    """
    EfficientNet-B0 modelini oluşturur ve son katmanı değiştirir.

    Args:
        num_classes: Sınıf sayısı (varsayılan: 8)
        dropout_rate: Dropout oranı (varsayılan: 0.3)
        pretrained: ImageNet ağırlıkları kullanılsın mı

    Returns:
        model: Hazırlanmış EfficientNet-B0 modeli
    """
    if num_classes is None:
        num_classes = NUM_CLASSES
    if dropout_rate is None:
        dropout_rate = DROPOUT_RATE

    # Pretrained EfficientNet-B0 yükle
    if pretrained:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        print("  EfficientNet-B0 (ImageNet pretrained) yüklendi")
    else:
        model = models.efficientnet_b0(weights=None)
        print("  EfficientNet-B0 (rastgele ağırlıklar) yüklendi")

    # -------------------------------------------------------
    # Son katmanı değiştir
    # EfficientNet-B0 orijinal classifier:
    #   Sequential(
    #     (0): Dropout(p=0.2)
    #     (1): Linear(in_features=1280, out_features=1000)
    #   )
    # Biz 1000 sınıfı 8 sınıfa düşürüyoruz
    # -------------------------------------------------------
    in_features = model.classifier[1].in_features  # 1280

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes)
    )

    print(f"   Son katman: {in_features} -> {num_classes} sınıf")
    print(f"   Dropout: {dropout_rate}")

    return model


def freeze_backbone(model):
    """
    Feature extraction modu: Backbone (özellik çıkarma katmanları) dondurulur,
    sadece son classifier katmanı eğitilir. Az veri varken faydalıdır.
    """
    for param in model.features.parameters():
        param.requires_grad = False
    print("  Backbone donduruldu (sadece classifier eğitilecek)")


def unfreeze_backbone(model):
    """
    Fine-tuning modu: Tüm katmanlar eğitime açılır.
    Daha fazla veri varken veya daha yüksek doğruluk istendiğinde kullanılır.
    """
    for param in model.parameters():
        param.requires_grad = True
    print("  Tüm katmanlar eğitime açıldı (fine-tuning)")


def count_parameters(model):
    """Model parametre sayısını hesaplar ve yazdırır"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n  Model Parametreleri:")
    print(f"   Toplam:      {total:,}")
    print(f"   Eğitilebilir: {trainable:,}")
    print(f"   Dondurulan:  {total - trainable:,}")

    return total, trainable
