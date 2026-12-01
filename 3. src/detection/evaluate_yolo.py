from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).resolve().parents[2]

model_path = project_root / "4. models" / "detection" / "best.pt"
results_path = project_root / "5. results" / "detection"


def evaluate_model():

    # Find the YOLO dataset configuration
    yaml_files = list(project_root.rglob("data.yaml"))

    if len(yaml_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one data.yaml, found {len(yaml_files)}"
        )

    data_path = yaml_files[0]

    print("Model Path:", model_path)
    print("Model Exists:", model_path.exists())
    print("Dataset YAML:", data_path)

    if not model_path.exists():
        raise FileNotFoundError("YOLO model weights not found.")

    model = YOLO(str(model_path))

    results = model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        plots=True,
        project=str(results_path),
        name="yolov8n_test",
        exist_ok=True
    )

    print("\nTest Evaluation Complete!")

    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP@50:", results.box.map50)
    print("mAP@50-95:", results.box.map)

    return results


if __name__ == "__main__":
    evaluate_model()