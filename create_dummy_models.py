import torch
from services.base_model import BinaryClassifier
import os

os.makedirs("models", exist_ok=True)

# Create dummy models
image_model = BinaryClassifier()
audio_model = BinaryClassifier()
video_model = BinaryClassifier()

# Save ONLY state_dict (PyTorch 2.6 safe)
torch.save(image_model.state_dict(), "models/image_model.pth")
torch.save(audio_model.state_dict(), "models/audio_model.pth")
torch.save(video_model.state_dict(), "models/video_model.pth")

print("✅ Dummy models saved safely using state_dict")
