# Lung Sound Disease Detection API 🫁🎧

An end-to-end deep learning system for automatic lung disease detection from respiratory sound recordings using spectrogram-based feature extraction and CNN feature fusion.

---

## 📌 Project Overview

This project presents a **FastAPI-based backend** that uses a **deep learning model** to classify lung sound recordings into multiple respiratory disease categories.  
The system converts raw audio signals into **Mel-spectrograms**, extracts deep features using pretrained CNN models, applies **feature fusion**, and performs final classification.

The API is designed to be easily integrated with **Flutter, Web, or Mobile applications**.

---

## 🧠 Supported Disease Classes

The model predicts one of the following classes:

- Asthma  
- Bronchitis (BRON)  
- Chronic Obstructive Pulmonary Disease (COPD)  
- Heart Failure  
- Lung Fibrosis  
- Pneumonia  
- Normal  

---

## 🏗️ System Architecture

Audio (.wav)
↓
Preprocessing (STFT + Mel Spectrogram)
↓
CNN Feature Extraction (Transfer Learning)
↓
Feature Fusion
↓
Fully Connected Classifier
↓
Disease Prediction + Confidence Score


---

## 🚀 Tech Stack

- **Backend:** FastAPI  
- **Deep Learning:** TensorFlow / Keras  
- **Audio Processing:** Librosa, NumPy, SciPy  
- **Model Deployment:** Uvicorn  
- **Model Format:** `.keras`  
- **Label Encoding:** scikit-learn, joblib  

---

## 📂 Project Structure

lung-sound-api/
│
├── api.py # FastAPI application
├── inference.py # Audio preprocessing & prediction logic
├── lung_sound_model.keras # Trained deep learning model
├── label_encoder.pkl # Label encoder for class names
├── requirements.txt # Python dependencies
└── README.md # Project documentation


---

👨‍💻 Author
Albraa Mostafa Alqady
Machine Learning & Deep Learning Student

