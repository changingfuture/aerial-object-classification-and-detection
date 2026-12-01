from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).resolve().parents[2]

model_path = project_root / "4. models" / "detection" / "best.pt"
model = YOLO(str(model_path))

def predict_image(image_path,conf= 0.25):
    results= model.predict(
        source= image_path,
        conf=conf,
        save=True,
        project=str(project_root / "5. results" / "detection"),
        name="predictions",
        verbose=False
    )
    return results

if __name__ == "__main__":
    image_path = Path(
        r"D:\Documents\Projects\aerial_object_classification_and_detection\1. dataset\test\bird\0a7e246b483ed57b_jpg.rf.446903614d856f120545c0fc350c2209.jpg"
    )
    print("Image exists:", image_path.exists())
    results = predict_image(image_path)

    print("Prediction Complete!")
    print("Result saved in: 5. results/detection/predictions")