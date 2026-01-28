import os
import io
import torch
import librosa
import numpy as np
from services.base_model import BinaryClassifier

MODEL_PATH = "models/audio_model.pth"
DEVICE = torch.device("cpu")

model = None

if os.path.exists(MODEL_PATH):
    try:
        model = BinaryClassifier()
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print("✅ Audio model loaded")
    except Exception as e:
        print("❌ Audio model load failed:", e)
        model = None

def detect_audio(file):
    if model is None:
        return "Model not available", 0.0

    try:
        audio_bytes = file.file.read()
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfcc = np.expand_dims(mfcc, axis=0)
        mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32)

        with torch.no_grad():
            output = model(mfcc_tensor)
            prob = torch.sigmoid(output.squeeze()).item()

        prediction = "AI-generated" if prob >= 0.5 else "Real"
        confidence = round(prob * 100, 2)

        return prediction, confidence

    except Exception as e:
        print("Audio detection error:", e)
        return "Detection failed", 0.0
