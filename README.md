# Speech Emotion Recognition Using Deep Learning

## CodeAlpha Internship – Task 2

### Project Overview
Speech Emotion Recognition is a deep learning-based project that identifies the emotion expressed in a speech audio recording.

The system uses MFCC (Mel-Frequency Cepstral Coefficients) features and two deep learning architectures: Convolutional Neural Network (CNN) and Long Short-Term Memory (LSTM).

### Objectives
- Recognize emotions from speech recordings.
- Extract meaningful audio features using MFCC.
- Train CNN and LSTM deep learning models.
- Predict emotions from uploaded WAV audio files.
- Display emotion probability scores through a Streamlit interface.

### Emotion Categories
The system recognizes eight emotion categories:

1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

### Dataset
**RAVDESS Speech Audio-only Dataset**

- 1,440 audio recordings
- 24 actors
- 8 emotion categories

Dataset source: https://zenodo.org/records/1188976

Please refer to the dataset's licence and attribution requirements when using or redistributing it.

### Technologies Used
- Python
- NumPy
- Pandas
- Librosa
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Streamlit
- Google Colab
- Visual Studio Code

### Model Architectures

**1. CNN (Convolutional Neural Network)**

- Conv1D layers
- Batch Normalization
- MaxPooling1D
- Dense layers
- Dropout
- Softmax output layer

**2. LSTM (Long Short-Term Memory)**

- Bidirectional LSTM
- LSTM layers
- Dropout
- Dense layers
- Softmax output layer

### Project Structure

```text
CodeAlpha_SpeechEmotionRecognition/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── CNN model files
│   └── LSTM model files
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── sequence_feature_extraction.py
│   ├── cnn_model.py
│   ├── lstm_model.py
│   └── model_training.py
│
├── notebooks/
├── outputs/
└── data/
```

### Application Features
- WAV audio file upload
- CNN and LSTM model selection
- MFCC feature extraction
- Emotion prediction
- Emotion probability scores
- Interactive Streamlit interface

### Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL provided by Streamlit.

### Model Evaluation

The CNN model achieved approximately 33.33% test accuracy in one recorded training run.

The final LSTM evaluation result and CNN vs LSTM comparison are yet to be documented.

### Disclaimer
The predicted emotion is an estimate based on vocal characteristics. It should not be considered a definitive assessment of a person's actual emotional state.

### Internship
Developed as part of the CodeAlpha Internship Program.

**Task:** Speech Emotion Recognition Using Deep Learning