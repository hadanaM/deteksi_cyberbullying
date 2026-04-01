import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import shap
import streamlit.components.v1 as components
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- 1. PENGATURAN HALAMAN ---
st.set_page_config(page_title="Deteksi Cyberbullying", layout="wide")

# --- 2. FUNGSI LOAD MODEL (DENGAN CACHE BIAR NGGAK LEMOT) ---
@st.cache_resource
def load_model():
    path = "./model_simpan"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return tokenizer, model










tokenizer, model = load_model()

# --- 3. FUNGSI PREDIKSI UNTUK SHAP ---
def predict_proba(texts):
    # Ubah ke list jika formatnya numpy array
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()
        
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Ubah output menjadi probabilitas 0-1
    probs = F.softmax(outputs.logits, dim=1).numpy()
    return probs

# --- 4. TAMPILAN ANTARMUKA (UI) ---
st.title("🛡️ Sistem Deteksi Cyberbullying")
st.markdown("**Model:** DistilBERT | **Explainability:** SHAP (Shapley Additive exPlanations)")

tweet_input = st.text_area("Masukkan teks tweet yang ingin diuji:", "Dasar anak bodoh, beraninya cuma di sosmed!")

if st.button("Analisis Teks"):
    if tweet_input.strip() == "":
        st.warning("Teks tidak boleh kosong!")
    else:
        with st.spinner("Menganalisis teks dan menghitung kontribusi kata..."):
            
            # --- TAHAP A: PREDIKSI ---
            probs = predict_proba([tweet_input])
            prob_bullying = probs[0][1] # Indeks 1 adalah kelas Bullying
            
            if prob_bullying > 0.5:
                label = "BULLYING 🚨"
                warna = "red"
            else:
                label = "BUKAN BULLYING ✅"
                warna = "green"
            
            # Tampilkan Rapor Hasil
            col1, col2 = st.columns(2)
            col1.markdown(f"### Hasil: :{warna}[{label}]")
            col2.metric("Probabilitas Bullying", f"{prob_bullying * 100:.2f}%")
            
            st.divider()
            
            # --- TAHAP B: EXPLAINABILITY DENGAN SHAP ---
            st.subheader("🔍 Kenapa AI memprediksi seperti itu?")
            st.caption("Grafik Force Plot di bawah ini menunjukkan kata mana yang mendorong ke arah Bullying (Merah/Pink) dan kata mana yang meredamnya (Biru).")
            
            masker = shap.maskers.Text(tokenizer)
            explainer = shap.Explainer(predict_proba, masker=masker)
            shap_values = explainer([tweet_input])
            
            # Render visualisasi SHAP ke dalam web
            force_plot = shap.plots.force(shap_values[0, ..., 1])
            shap_html = f"<head>{shap.getjs()}</head><body>{force_plot.html()}</body>"
            components.html(shap_html, height=200)