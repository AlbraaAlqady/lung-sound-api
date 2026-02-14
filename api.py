 # api.py
# ===============================
# Lung Sound Classification API
# ===============================

from fastapi import FastAPI, UploadFile, File
import shutil
import os

from inference import predict_from_wav

app = FastAPI(
    title="Lung Sound Disease Detection API",
    description="Upload a lung sound WAV file and get predicted disease",
    version="1.0"
)

TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # حفظ الملف مؤقتًا
    file_path = os.path.join(TEMP_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # التنبؤ
    disease, confidence = predict_from_wav(file_path)

    # حذف الملف المؤقت
    os.remove(file_path)

    return {
        "disease": disease,
        "confidence": round(confidence, 3)
    }
