from pathlib import Path
import sys

project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "3. src"
sys.path.append(str(src_path))

from models.predict_cnn import predict_image as classify_image
from detection.predict import predict_image as detect_image

def run_inference(image_path):

    # CNN classification
    label, prob = classify_image(image_path)

    if label == "drone":
        confidence = float(prob)
    else:
        confidence = 1 - float(prob)

    # YOLO detection
    detections = detect_image(image_path)

    print("\n---  Classification  ---")
    print("Class: ",label)
    print("Confidence: ", round(confidence*100,2), "%")

    print("\n---  Detection  ---")
    for result in detections:
        for box in result.boxes:
            class_id= int(box.cls[0])
            box_conf = float(box.conf[0])
            class_name = result.names[class_id]

            print(f"{class_name}: {box_conf*100:.2f}% confidence")
    return label, confidence, detections

if __name__ == "__main__":
    image_path = Path(
        r"D:\Documents\Projects\aerial_object_classification_and_detection\1. dataset\test\bird\0a7e246b483ed57b_jpg.rf.446903614d856f120545c0fc350c2209.jpg"
    )
    run_inference(image_path)