
import streamlit as st
import joblib
import re
import html
from pathlib import Path

st.set_page_config(
    page_title="SENTISIA",
    page_icon="💬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "sentisia_best_pipeline.joblib"

def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("💬 SENTISIA")
st.subheader("Analisis Sentimen Bahasa Indonesia")

st.write(
    "Aplikasi analisis sentimen teks Bahasa Indonesia "
    "menggunakan NLP dan Machine Learning."
)

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.divider()

text_input = st.text_area(
    "Masukkan teks yang ingin dianalisis:",
    placeholder="Contoh: Pelayanannya sangat bagus dan memuaskan."
)

if st.button("Analisis Sentimen", type="primary"):
    if text_input.strip():
        prediction = model.predict([clean_text(text_input)])[0]

        labels = {
            "positive": ("🟢", "POSITIF"),
            "neutral": ("🟡", "NETRAL"),
            "negative": ("🔴", "NEGATIF")
        }

        emoji, result = labels.get(
            prediction,
            ("🔎", prediction.upper())
        )

        st.success(f"{emoji} Hasil Sentimen: {result}")
        st.write("Teks:", text_input)

    else:
        st.warning("Masukkan teks terlebih dahulu.")

st.divider()
st.caption("SENTISIA | Analisis Sentimen Bahasa Indonesia")
