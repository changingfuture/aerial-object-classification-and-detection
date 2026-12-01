from pathlib import Path
from ultralytics import YOLO

def check_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    print("Dataset Path: ", dataset_path)
    print("Dataset Exists: ", dataset_path.exists())

    if not dataset_path.exists():
        print("Dataset not found.")
        return
    print("Dataset directory is accessible")
if __name__ == "__main__":
    print("Detection Dataset Checker")

def evaluate_model():
    model = YOLO("path/to/best.pt")
    results = model.val(
        data= ("path/to/best.pkl"),
        split="test",
        imgs= 640
    )
    return results

if __name__ == "__main__":
    evaluate_model()