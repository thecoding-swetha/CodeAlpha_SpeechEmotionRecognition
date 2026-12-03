
import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
import tempfile
import os

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Page configuration
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload a speech audio file to estimate "
    "the emotion expressed in the voice."
)

# Model selection
model_type = st.selectbox(
    "Choose a model",
    ["LSTM", "CNN"]
)

# Load selected model
@st.cache_resource
def load_model(model_type):

    if model_type == "LSTM":
        model = tf.keras.models.load_model(
            MODEL_DIR / "lstm_emotion_model.keras"
        )
        mean = np.load(MODEL_DIR / "lstm_mean.npy")
        std = np.load(MODEL_DIR / "lstm_std.npy")
        classes = np.load(MODEL_DIR / "emotion_classes.npy")

    else:
        model = tf.keras.models.load_model(
            MODEL_DIR / "cnn_emotion_model.keras"
        )
        mean = np.load(MODEL_DIR / "cnn_mean.npy")
        std = np.load(MODEL_DIR / "cnn_std.npy")
        classes = np.load(MODEL_DIR / "cnn_emotion_classes.npy")

    return model, mean, std, classes


try:
    model, mean, std, classes = load_model(model_type)
    st.success(f"{model_type} model loaded successfully!")

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# Upload audio
uploaded_file = st.file_uploader(
    "Upload a WAV audio file",
    type=["wav"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Analyse Emotion"):

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            # Load audio
            audio, sr = librosa.load(
                temp_path,
                sr=22050,
                duration=3,
                offset=0.5
            )

            # Extract MFCC features
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=40
            )

            if model_type == "LSTM":

                max_frames = 130

                if mfcc.shape[1] < max_frames:
                    padding = max_frames - mfcc.shape[1]
                    mfcc = np.pad(
                        mfcc,
                        ((0, 0), (0, padding))
                    )
                else:
                    mfcc = mfcc[:, :max_frames]

                mfcc = mfcc.T
                mfcc = np.expand_dims(mfcc, axis=0)

            else:
                # CNN uses mean MFCC features
                mfcc = np.mean(mfcc, axis=1)
                mfcc = mfcc.reshape(1, 40, 1)

            # Normalize using saved training statistics
            mfcc = (mfcc - mean) / std

            # Predict emotion
            prediction = model.predict(
                mfcc,
                verbose=0
            )

            predicted_index = np.argmax(prediction)
            emotion = classes[predicted_index]

            st.subheader("Predicted Emotion")
            st.success(str(emotion).capitalize())

            st.subheader("Emotion Probability Scores")

            for name, score in zip(classes, prediction[0]):
                st.write(
                    f"{str(name).capitalize()}: {score * 100:.2f}%"
                )
                st.progress(float(score))

        except Exception as error:
            st.error(f"Audio analysis failed: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

