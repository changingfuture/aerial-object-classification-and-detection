import sys
from pathlib import Path
from PIL import Image

# Find project root
project_root = Path(__file__).resolve().parents[2]

# Add src to Python path
sys.path.append(str(project_root / "3. src"))

from models.predict_cnn import predict_image

# Test dataset path
test_path = project_root / "1. dataset" / "test"

# Get class folders
classes = ["bird", "drone"]

correct = 0
total = 0

print("\nCNN Generalization Testing\n")

for class_name in classes:

    class_path = test_path / class_name

    images = list(class_path.glob("*"))

    print(f"\nTesting class: {class_name}")

    for image_path in images:

        try:
            image = Image.open(image_path)

            prediction, confidence = predict_image(image)

            total += 1

            if prediction == class_name:
                correct += 1

            print(
                f"{image_path.name} | "
                f"Actual: {class_name} | "
                f"Predicted: {prediction} | "
                f"Confidence: {confidence:.4f}"
            )

        except Exception as e:
            print(f"Error processing {image_path.name}: {e}")

print("\nTesting Complete")
print(f"Total Images: {total}")
print(f"Correct Predictions: {correct}")
print(f"Accuracy: {(correct / total) * 100:.2f}%")