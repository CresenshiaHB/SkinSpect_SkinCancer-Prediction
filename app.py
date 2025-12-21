import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
import os
import gdown
import gc

# ======================
# CONFIG & MODEL IDS
# ======================
# Daftar ID Google Drive untuk ke-3 model Anda
MODELS_CONFIG = {
    "resnet_95_fold_1.h5": "1EGG-PcaK7Cz9r_coCKzb4UyL7bTOZefQ",
    "resnet_95_fold_2.h5": "1NtetSzivMd4OegL7vHXD4UKHRHZQqIVW",
    "resnet_95_fold_3.h5": "1wc45MXS7p2K5HtNQT43ianw4PbL2ZQKY"
}

IMG_SIZE = 224
# Menggunakan Threshold Ajaib hasil tuning Anda (0.69)
THRESHOLD = 0.69 

st.set_page_config(
    page_title="Skin Cancer Detector (Ensemble)",
    page_icon="🩺",
    layout="centered"
)

# ======================
# CUSTOM CSS (Tetap sama)
# ======================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; background-color: #F5F5F5; }
h1, h2, h3 { color: #2F4157; }
p, li { color: #577C8E; font-size: 15px; }
.section-card { background-color: #FFFFFF; padding: 24px; border-radius: 14px; box-shadow: 0 4px 10px rgba(0,0,0,0.04); margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)

# ======================
# HELPER FUNCTIONS
# ======================

def download_models():
    """Mengunduh semua model jika belum ada di lokal."""
    for filename, gdrive_id in MODELS_CONFIG.items():
        if not os.path.exists(filename):
            with st.spinner(f"Downloading {filename}..."):
                url = f"https://drive.google.com/uc?id={gdrive_id}"
                gdown.download(url, filename, quiet=False)

def preprocess_image(img: Image.Image):
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img).astype(np.float32)
    img = preprocess_input(img)  # 🔥 Wajib untuk ResNet50
    return np.expand_dims(img, axis=0)

# ======================
# ENSEMBLE PREDICTION ENGINE
# ======================
def get_ensemble_prediction(img_array):
    """
    Memuat model satu per satu untuk menghemat RAM.
    Menggabungkan hasil prediksi dari 3 fold.
    """
    download_models()
    all_preds = []
    
    progress_bar = st.progress(0)
    for i, filename in enumerate(MODELS_CONFIG.keys()):
        # 1. Load Model
        model = tf.keras.models.load_model(filename)
        
        # 2. Predict (Single image)
        preds = model.predict(img_array, verbose=0)[0]
        all_preds.append(preds)
        
        # 3. Cleanup Memory (Krusial untuk Streamlit Cloud)
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        
        progress_bar.progress((i + 1) / 3)
    
    # Rata-rata dari 3 fold
    avg_preds = np.mean(all_preds, axis=0)
    return avg_preds

# ======================
# UI HEADER
# ======================
st.markdown("""
<div class="section-card">
    <h1>🩺 Skin Cancer Detection (Ensemble Mode)</h1>
    <p>Aplikasi ini menggunakan <b>3 Model ResNet50 (Cross-Validation)</b> yang digabungkan 
    untuk memberikan akurasi yang lebih stabil (91.36%).</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, use_column_width=True)

    # Jalankan Prediksi Ensemble
    with st.spinner("Analyzing with Ensemble Models..."):
        img_array = preprocess_image(image)
        avg_preds = get_ensemble_prediction(img_array)

    # Sesuai training log Anda: Benign (index 0), Malignant (index 1)
    p_benign = float(avg_preds[0])
    p_malignant = float(avg_preds[1])

    st.markdown('<div class="section-card"><h3>🔍 Ensemble Result</h3></div>', unsafe_allow_html=True)

    # Logika menggunakan Threshold Ajaib (0.69)
    if p_malignant >= THRESHOLD:
        st.error(f"""
        ⚠️ **Malignant (Potentially Cancerous)**
        
        **Confidence Score:** {p_malignant:.2%}
        Model mengindikasikan probabilitas tinggi bahwa lesi ini bersifat ganas.
        
        **Rekomendasi:**
        Segera konsultasikan dengan dokter kulit atau profesional kesehatan untuk pemeriksaan lebih lanjut.
        """)
    else:
        st.success(f"""
        ✅ **Benign (Non-cancerous)**
        
        **Confidence Score:** {p_benign:.2%}
        Model menyarankan bahwa lesi ini kemungkinan besar jinak.
        
        **Rekomendasi:**
        Tetap pantau jika terjadi perubahan bentuk atau warna. Jika ragu, hubungi dokter.
        """)

st.markdown("""
<p style="font-size:12px; color:#577C8E; text-align:center; margin-top:40px;">
⚠️ Tool ini hanya untuk tujuan edukasi/riset. 91.36% akurasi tidak menggantikan diagnosis medis profesional.
</p>
""", unsafe_allow_html=True)
