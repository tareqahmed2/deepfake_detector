import cv2
import torch
import numpy as np
from torchvision import models, transforms
import torch.nn.functional as F
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# LOAD MODEL (MUST MATCH TRAINING)
# ===============================
model = models.resnet18(weights=None)   # IMPORTANT
model.fc = torch.nn.Linear(model.fc.in_features, 2)  # ✅ 2 classes

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "video_model.pth"
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ===============================
# TRANSFORMS
# ===============================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# ===============================
# VIDEO DETECTOR
# ===============================
def detect_video(upload_file):
    temp_path = f"temp_{upload_file.filename}"

    with open(temp_path, "wb") as f:
        f.write(upload_file.file.read())

    cap = cv2.VideoCapture(temp_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 1

    fake_probs = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # sample 1 frame per second
        if frame_idx % fps != 0:
            frame_idx += 1
            continue

        frame_idx += 1

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = transform(frame_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)

            fake_prob = probs[0][0].item()  # fake = class 0

        fake_probs.append(fake_prob)

    cap.release()
    os.remove(temp_path)

    if not fake_probs:
        return {"error": "No frames analyzed"}

    avg_fake = float(np.mean(fake_probs))

    # ===============================
    # DECISION LOGIC
    # ===============================
    if avg_fake >= 0.6:
        label = "AI-generated"
    elif avg_fake <= 0.4:
        label = "Real"
    else:
        label = "Uncertain"

    return {
        "label": label,
        "confidence": round(avg_fake * 100, 2),
        "frames_analyzed": len(fake_probs)
    }
