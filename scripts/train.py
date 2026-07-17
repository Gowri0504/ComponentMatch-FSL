from ultralytics import YOLO
from pathlib import Path
import torch

# -----------------------------
# Configuration
# -----------------------------
DATASET_PATH = r"D:\7th-Sem Proj\Dataset\PCB Components.v2i.yolov8\data.yaml"

MODEL = "yolov8n.pt"

EPOCHS = 50

IMAGE_SIZE = 640

BATCH_SIZE = 16

PROJECT_NAME = "PCB_Component_Detection"

RUN_NAME = "YOLOv8_Training"

# -----------------------------
# Check GPU
# -----------------------------
device = 0 if torch.cuda.is_available() else "cpu"

print("=" * 50)
print("Device :", device)
print("=" * 50)

# -----------------------------
# Load Model
# -----------------------------
model = YOLO(MODEL)

# -----------------------------
# Train
# -----------------------------
results = model.train(
    data=DATASET_PATH,
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=device,
    workers=4,
    optimizer="auto",
    project=PROJECT_NAME,
    name=RUN_NAME,
    patience=20,
    save=True,
    cache=False,
    plots=True,
)

print("\nTraining Completed Successfully!")