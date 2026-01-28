import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from collections import Counter

def main():
    # ===============================
    # PATH CONFIG
    # ===============================
    CURRENT_DIR = os.path.dirname(__file__)
    BACKEND_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
    DATA_DIR = os.path.join(BACKEND_DIR, "dataset", "video_faces")
    SAVE_PATH = os.path.join(BACKEND_DIR, "models", "video_model.pth")

    # ===============================
    # TRAINING CONFIG
    # ===============================
    BATCH_SIZE = 16
    EPOCHS = 10
    LEARNING_RATE = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", DEVICE)
    print("Dataset path:", DATA_DIR)

    # ===============================
    # TRANSFORMS
    # ===============================
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    # ===============================
    # LOAD DATASET
    # ===============================
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    print("Classes:", dataset.classes)

    class_count = Counter(dataset.targets)
    print("Class distribution:", class_count)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0  # ✅ WINDOWS SAFE
    )

    # ===============================
    # MODEL
    # ===============================
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(DEVICE)

    # ===============================
    # LOSS & OPTIMIZER
    # ===============================
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ===============================
    # TRAINING LOOP
    # ===============================
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

    # ===============================
    # SAVE MODEL
    # ===============================
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), SAVE_PATH)

    print("Training complete")
    print("Model saved at:", SAVE_PATH)

# ===============================
# ENTRY POINT (REQUIRED ON WINDOWS)
# ===============================
if __name__ == "__main__":
    main()
