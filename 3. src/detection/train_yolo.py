from pathlib import Path
from ultralytics import YOLO
project_root = Path(__file__).resolve().parents[2]

def train_model():

    model = YOLO("yolov8n.pt")

    results = model.train(
        data="path/to/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        project=str(project_root / "4. models" / "detection" / "training_runs"),
        name="bird_drone_yolov8n"
    )
    return results

if __name__ == "__main__":
    train_model()