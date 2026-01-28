import os
import io
import torch
from torchvision import transforms
from PIL import Image
from services.base_model import BinaryClassifier

MODEL_PATH = "models/image_model.pth"
DEVICE = torch.device("cpu")

model = None

if os.path.exists(MODEL_PATH):
    try:
        model = BinaryClassifier()
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print("✅ Image model loaded")
    except Exception as e:
        print("❌ Image model load failed:", e)
        model = None

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

def detect_image(file):
    if model is None:
        return "Model not available", 0.0

    try:
        image_bytes = file.file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(image_tensor)
            prob = torch.sigmoid(output.squeeze()).item()

        prediction = "AI-generated" if prob >= 0.5 else "Real"
        confidence = round(prob * 100, 2)

        return prediction, confidence

    except Exception as e:
        print("Image detection error:", e)
        return "Detection failed", 0.0
