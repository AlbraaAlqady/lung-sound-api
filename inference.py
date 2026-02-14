# inference.py
# ===============================
# Lung Sound Inference Pipeline
# ===============================

import librosa
import numpy as np
import tensorflow as tf
import joblib

from tensorflow.keras.models import load_model
from tensorflow.keras.applications import EfficientNetB0, ResNet50, MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model


# ===============================
# Load model and labels
# ===============================
# Load trained classifier
classifier = load_model('/content/drive/MyDrive/model/lung_sound_model.keras')

# Load label encoder
le = joblib.load('/content/drive/MyDrive/model/label_encoder.pkl')
class_names = le.classes_


# ===============================
# Parameters (same as training)
# ===============================
SR = 2000
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 128
MAX_LEN = 8000
IMG_SIZE = 224


# ===============================
# Feature extractors
# ===============================
def build_extractor(base_model):
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    return Model(base_model.input, x)


eff_extractor = build_extractor(
    EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

res_extractor = build_extractor(
    ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

mob_extractor = build_extractor(
    MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
)


# ===============================
# Audio processing
# ===============================
def pad_signal(signal):
    if len(signal) < MAX_LEN:
        return np.pad(signal, (0, MAX_LEN - len(signal)))
    return signal[:MAX_LEN]


def audio_to_mel_image(wav_path):
    signal, _ = librosa.load(wav_path, sr=SR)
    signal = pad_signal(signal)

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel_db = mel_db[..., np.newaxis]
    mel_rgb = np.repeat(mel_db, 3, axis=-1)

    mel_rgb = tf.image.resize(mel_rgb, (IMG_SIZE, IMG_SIZE))
    mel_rgb = tf.expand_dims(mel_rgb, axis=0)

    return mel_rgb


# ===============================
# Feature fusion
# ===============================
def extract_fused_features(mel_img):
    f1 = eff_extractor.predict(mel_img)
    f2 = res_extractor.predict(mel_img)
    f3 = mob_extractor.predict(mel_img)

    return np.concatenate([f1, f2, f3], axis=1)


# ===============================
# Final prediction function
# ===============================
def predict_from_wav(wav_path):
    mel_img = audio_to_mel_image(wav_path)
    fused_features = extract_fused_features(mel_img)

    prediction = classifier.predict(fused_features)
    idx = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return class_names[idx], confidence




    from inference import predict_from_wav

disease, confidence = predict_from_wav('/content/drive/MyDrive/BP104_Asthma,E W,P L U,45,F.wav')
print("Disease:", disease)
print("Confidence:", confidence)
