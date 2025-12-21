import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
import os
import gdown
import gc

# === Configuration & Load The Model ===
MODELS_CONFIG = {
    "resnet_95_fold_1.h5": "1EGG-PcaK7Cz9r_coCKzb4UyL7bTOZefQ",
    "resnet_95_fold_2.h5": "1NtetSzivMd4OegL7vHXD4UKHRHZQqIVW",
    "resnet_95_fold_3.h5": "1wc45MXS7p2K5HtNQT43ianw4PbL2ZQKY"
}

IMG_SIZE = 224
THRESHOLD = 0.995

st.set_page_config(
    page_title="Skin Cancer Detector",
    page_icon="🩺",
    layout="centered"
)

# === Custom CSS ===
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; background-color: #F5F5F5; }
h1, h2, h3 { color: #2F4157; }
p, li { color: #577C8E; font-size: 15px; }
.section-card { background-color: #FFFFFF; padding: 24px; border-radius: 14px; box-shadow: 0 4px 10px rgba(0,0,0,0.04); margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)

def download_models():
    for filename, gdrive_id in MODELS_CONFIG.items():
        if not os.path.exists(filename):
            url = f"https://drive.google.com/uc?id={gdrive_id}"
            gdown.download(url, filename, quiet=True)
            
def preprocess_image(img: Image.Image):
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img).astype(np.float32)
    img = preprocess_input(img)
    return np.expand_dims(img, axis=0)

# === Prediction ===
def get_ensemble_prediction(img_array):
    download_models()
    all_preds = []
    
    progress_bar = st.progress(0)
    for i, filename in enumerate(MODELS_CONFIG.keys()):
        # Load Model
        model = tf.keras.models.load_model(filename)
        
        # Predict (Single image)
        preds = model.predict(img_array, verbose=0)[0]
        all_preds.append(preds)
        
        # Cleanup Memory
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        
        progress_bar.progress((i + 1) / 3)
    
    avg_preds = np.mean(all_preds, axis=0)
    return avg_preds

# === Streamlit UI ===
st.markdown("""
<div class="section-card">
    <h1>🩺 Skin Cancer Detection</h1>
    <p>This application uses 3 ResNet50 models (Cross-Validation) that are combined to provide more stable accuracy (92.42%).</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, use_column_width=True)

    img_array = preprocess_image(image)

    with st.spinner("Analyzing image..."):
        preds = get_ensemble_prediction(img_array)

    p_benign = float(preds[0])
    p_malignant = float(preds[1])

    st.markdown("""
    <div class="section-card">
        <h3>🔍 Prediction Result</h3>
    </div>
    """, unsafe_allow_html=True)

    if p_malignant >= THRESHOLD:
        st.error("""
        ⚠️ **Malignant (Potentially Cancerous)**

        The model indicates a higher probability that this lesion may be malignant.
        This does **not** confirm a medical diagnosis.

        **Recommendation:**
        Please consult a qualified healthcare professional or dermatologist
        for further examination and diagnosis as soon as possible.
        """)
    else:
        st.success("""
        ✅ **Benign (Non-cancerous)**

        The model suggests that the lesion is more likely benign.
        While this is generally not dangerous, it is still recommended to
        monitor any changes in size, color, or shape over time.

        **Recommendation:**
        Seek medical advice if you notice unusual changes or symptoms.
        """)

st.markdown("""
<p style="font-size:12px; color:#577C8E; text-align:center; margin-top:40px;">
⚠️ This tool is intended for educational and research purposes only.
It does not replace professional medical diagnosis or advice.
</p>
""", unsafe_allow_html=True)




