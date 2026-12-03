from pathlib import Path
import numpy as np
import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from preprocessing import extract_mfcc, SAMPLE_RATE

PROJECT_DIR = Path(__file__).resolve().parents[1]
CNN_PATH = PROJECT_DIR / "models" / "cnn_ser_model.keras"
LSTM_PATH = PROJECT_DIR / "models" / "lstm_ser_model.keras"
ENCODER_PATH = PROJECT_DIR / "models" / "label_encoder.npy"

st.set_page_config(page_title="Speech Emotion Recognition", layout="centered")
st.title("Speech Emotion Recognition (SER)")


@st.cache_resource
def load_artifacts():
    cnn = tf.keras.models.load_model(CNN_PATH)
    lstm = tf.keras.models.load_model(LSTM_PATH)
    classes = np.load(ENCODER_PATH, allow_pickle=True)
    return cnn, lstm, classes


uploaded_file = st.file_uploader("Upload a WAV speech file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")

    signal, sr = librosa.load(uploaded_file, sr=SAMPLE_RATE)
    fig, ax = plt.subplots(figsize=(8, 2.5))
    librosa.display.waveshow(signal, sr=sr, ax=ax, color="#2b5c8f")
    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (s)")
    st.pyplot(fig)

    uploaded_file.seek(0)
    mfcc = extract_mfcc(uploaded_file)

    cnn_model, lstm_model, classes = load_artifacts()

    cnn_input = mfcc[np.newaxis, ..., np.newaxis]
    lstm_input = np.transpose(mfcc, (1, 0))[np.newaxis]

    cnn_probs = cnn_model.predict(cnn_input, verbose=0)[0]
    lstm_probs = lstm_model.predict(lstm_input, verbose=0)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("CNN Prediction")
        st.metric("Emotion", classes[np.argmax(cnn_probs)].upper(), f"{np.max(cnn_probs):.1%} confidence")
    with col2:
        st.subheader("LSTM Prediction")
        st.metric("Emotion", classes[np.argmax(lstm_probs)].upper(), f"{np.max(lstm_probs):.1%} confidence")