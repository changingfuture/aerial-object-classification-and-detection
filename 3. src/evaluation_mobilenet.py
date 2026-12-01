import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from preprocessing.dataset_loader import test_ds
from sklearn.metrics import confusion_matrix, classification_report

project_path = Path(__file__).resolve().parent.parent
model_path = project_path / "4. models" / "best_mobilenet.keras"

model = tf.keras.models.load_model(model_path)
print("MobileNetV2 successfully loaded.")
print("Test Batches: ", len(test_ds))

test_loss, test_accuracy = model.evaluate(test_ds)
print("\nTest Loss: ", test_loss)
print("\nTest Accuracy: ", test_accuracy)

y_true = np.concatenate([labels.numpy() for images, labels in test_ds])
y_prob = model.predict(test_ds)
y_pred = (y_prob > 0.5).astype(int).flatten()

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm, annot=True,
    fmt="d", cmap="Blues",
    xticklabels=["Bird","Drone"], yticklabels=["Bird","Drone"]
)

plt.title("MobileNetV2 - Confuson Matrix")
plt.xlabel("Prediction Label")
plt.ylabel("True Label")
plt.savefig(project_path / "5. results" / "plots" / "mobilenet_cm.png")
plt.show()

report = classification_report(
    y_true, y_pred,
    target_names=["Bird","Drone"]
)
print("\nClassification Report:\n")
print(report)

result_path = project_path / "5. results" / "metrics"
result_path.mkdir(exist_ok=True)
with open(result_path / "mobilenet_classification_report.txt", "w") as f:
    f.write(report)