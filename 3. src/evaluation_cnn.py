import sys
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root / "3. src"))

from models.predict_cnn import predict_image

test_path = project_root / "1. dataset" / "test"
print("Test Path:", test_path)
print("Path Exists:", test_path.exists())

classes = ["bird", "drone"]
mistakes = []
correct = 0
total = 0

for class_name in classes:
    class_path = test_path / class_name

    for image_path in class_path.glob("*"):
        try:
            image = Image.open(image_path)
            prediction, score = predict_image(image)

            total += 1

            if prediction == class_name:
                correct += 1
            else:
                mistakes.append((image_path.name, class_name, prediction, score))

        except Exception as e:
            print(f"Error: {image_path.name} | {e}")

print("\n--- CNN Error Analysis ---")
print(f"Total Images: {total}")
print(f"Correct: {correct}")
print(f"Incorrect: {len(mistakes)}")
print(f"Accuracy: {(correct / total) * 100:.2f}%")

print("\n--- Misclassified Images ---")

for name, actual, predicted, score in mistakes:
    print(f"{name} | Actual: {actual} | Predicted: {predicted} | Score: {score:.4f}")

plt.figure(figsize=(16, 12))

for i, (name, actual, predicted, score) in enumerate(mistakes):
    image_path = test_path / actual / name
    image = Image.open(image_path)

    plt.subplot(4, 6, i + 1)
    plt.imshow(image)
    plt.title(f"Actual: {actual}\nPredicted: {predicted}")
    plt.axis("off")

plt.tight_layout()
plt.show()