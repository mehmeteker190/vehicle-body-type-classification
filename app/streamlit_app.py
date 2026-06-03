"""
streamlit_app.py - Araç Gövde Tipi Sınıflandırma Web Arayüzü

Arayüz Bileşenleri (Proje dokümanından):
1. Görüntü Yükleme Alanı (file upload / drag & drop)
2. Görüntü Önizlemesi
3. Tahmin Yap Butonu
4. Tahmin Sonucu (sınıf adı + güven skoru)
5. 8 Sınıf Olasılık Dağılımı (bar chart)
6. Görsel + Sonuç Yan Yana

Kullanım:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# src/ klasörünü path'e ekle
app_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(app_dir)
src_dir = os.path.join(project_root, "src")
sys.path.insert(0, src_dir)

from predict import load_model, predict_from_pil
from utils import CLASS_NAMES_TR, FOLDER_TO_LABEL, get_model_path

# ============================================================
# Sayfa Yapılandırması
# ============================================================
st.set_page_config(
    page_title="Araç Gövde Tipi Sınıflandırma",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# CSS Stilleri
# ============================================================
st.markdown("""
<style>
    /* Ana arka plan */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }

    /* Başlık stili */
    .main-title {
        text-align: center;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .sub-title {
        text-align: center;
        color: #a0a0c0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Sonuç kartı */
    .result-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(0, 210, 255, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }

    .predicted-class {
        font-size: 2.2rem;
        font-weight: 800;
        color: #00d2ff;
        margin: 0.5rem 0;
    }

    .confidence-score {
        font-size: 1.4rem;
        color: #4ade80;
        font-weight: 600;
    }

    .inference-time {
        font-size: 0.9rem;
        color: #888;
        margin-top: 0.5rem;
    }

    /* Upload alanı */
    .upload-area {
        border: 2px dashed rgba(0, 210, 255, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        background: rgba(255, 255, 255, 0.03);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Model Yükleme (Cache ile — sadece 1 kez yüklenir)
# ============================================================
@st.cache_resource
def load_cached_model():
    """Modeli cache'leyerek yükler (her seferinde yeniden yüklenmez)"""
    try:
        model, idx_to_label, class_to_idx, device = load_model()
        return model, idx_to_label, class_to_idx, device, None
    except FileNotFoundError as e:
        return None, None, None, None, str(e)


# ============================================================
# Ana Sayfa
# ============================================================
def main():
    # Başlık
    st.markdown('<h1 class="main-title">🚗 Araç Gövde Tipi Sınıflandırma</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">EfficientNet-B0 ile 8 farklı araç gövde tipini sınıflandırın</p>', unsafe_allow_html=True)

    # Model yükleme
    model, idx_to_label, class_to_idx, device, error = load_cached_model()

    if error:
        st.error(f"⚠️ Model yüklenemedi: {error}")
        st.info("Lütfen önce modeli eğitin: `python src/train.py`")
        return

    st.success("✅ Model yüklendi ve hazır!")

    # -------------------------------------------------------
    # Görsel Yükleme Alanı
    # -------------------------------------------------------
    st.markdown("---")
    st.markdown("### 📤 Görsel Yükleyin")

    uploaded_file = st.file_uploader(
        "Bir araç görseli seçin veya sürükleyip bırakın",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Desteklenen formatlar: JPG, PNG, BMP, WEBP"
    )

    if uploaded_file is not None:
        # Görseli aç
        image = Image.open(uploaded_file).convert("RGB")

        # -------------------------------------------------------
        # Yan yana layout: Görsel + Sonuç
        # -------------------------------------------------------
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("### 🖼️ Yüklenen Görsel")
            st.image(image, caption=uploaded_file.name, use_container_width=True)

        with col2:
            st.markdown("### 🎯 Tahmin Sonucu")

            # Tahmin Yap butonu
            if st.button("🔍 Tahmin Yap", use_container_width=True, type="primary"):
                with st.spinner("Tahmin yapılıyor..."):
                    result = predict_from_pil(image, model, idx_to_label, device)

                # Sonuç kartı
                st.markdown(f"""
                <div class="result-card">
                    <div style="color: #a0a0c0; font-size: 1rem;">Tahmin Edilen Sınıf</div>
                    <div class="predicted-class">{result['predicted_class_tr']}</div>
                    <div class="confidence-score">Güven: {result['confidence']:.1%}</div>
                    <div class="inference-time">Tahmin süresi: {result['inference_time']:.3f} saniye</div>
                </div>
                """, unsafe_allow_html=True)

                # -------------------------------------------------------
                # Olasılık Dağılımı Bar Chart
                # -------------------------------------------------------
                st.markdown("### 📊 Sınıf Olasılık Dağılımı")

                # Verileri hazırla
                prob_data = []
                for class_name, prob in result['probabilities'].items():
                    label_num = FOLDER_TO_LABEL[class_name]
                    display_name = CLASS_NAMES_TR[label_num]
                    prob_data.append({
                        "Sınıf": display_name,
                        "Olasılık": prob,
                        "Yüzde": f"{prob:.1%}"
                    })

                prob_data.sort(key=lambda x: x["Olasılık"], reverse=True)

                # Matplotlib bar chart
                fig, ax = plt.subplots(figsize=(8, 5))
                fig.patch.set_facecolor('#0e1117')
                ax.set_facecolor('#0e1117')

                classes = [d["Sınıf"] for d in prob_data]
                probs = [d["Olasılık"] for d in prob_data]
                colors = ['#00d2ff' if p == max(probs) else '#3a7bd5' for p in probs]

                bars = ax.barh(classes[::-1], probs[::-1], color=colors[::-1], height=0.6)
                ax.set_xlim(0, 1)
                ax.set_xlabel('Olasılık', color='white', fontsize=11)
                ax.tick_params(colors='white', labelsize=10)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['bottom'].set_color('#333')
                ax.spines['left'].set_color('#333')

                # Bar üzerine yüzde yaz
                for bar, prob in zip(bars, probs[::-1]):
                    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                            f'{prob:.1%}', va='center', color='white', fontsize=10)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # Session state'e kaydet
                st.session_state['last_result'] = result

    else:
        # Yükleme bekleniyor
        st.markdown("""
        <div class="upload-area">
            <h3 style="color: #a0a0c0;">📁 Buraya bir araç görseli yükleyin</h3>
            <p style="color: #666;">Desteklenen formatlar: JPG, PNG, BMP, WEBP</p>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------
    # Sidebar: Sınıf Bilgileri
    # -------------------------------------------------------
    with st.sidebar:
        st.markdown("### 📋 Sınıflar")
        for num, name in CLASS_NAMES_TR.items():
            st.markdown(f"**{num}.** {name}")

        st.markdown("---")
        st.markdown("### ℹ️ Model Bilgileri")
        st.markdown("- **Model:** EfficientNet-B0")
        st.markdown("- **Framework:** PyTorch")
        st.markdown(f"- **Sınıf Sayısı:** {len(CLASS_NAMES_TR)}")
        st.markdown(f"- **Giriş Boyutu:** 224×224")


if __name__ == "__main__":
    main()
