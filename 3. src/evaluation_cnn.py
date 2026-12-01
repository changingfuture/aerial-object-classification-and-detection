import tensorflow as tf
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing.dataset_loader import test_ds
from sklearn.metrics import confusion_matrix,classification_report

project_path = Path(__file__).resolve().parent.parent
model_path= project_path / "4. models" / "best_cnn.keras"

model = tf.keras.models.load_model(model_path)
print("Model successfully loaded.")
print("Test Batches: ", len(test_ds))

test_loss, test_accuracy = model.evaluate(test_ds)
print("\nTest Loss: ", test_loss)
print("\nTest Accuracy: ", test_accuracy)

y_true = np.concatenate([labels.numpy() for images, labels in test_ds])
y_prob= model.predict(test_ds)
y_pred = (y_prob > 0.5).astype(int).flatten()
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True, fmt="d",
    cmap="Blues",
    xticklabels=["Bird","Drone"] , yticklabels=["Bird","Drone"]
)

plt.title("Custom CNN - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.savefig(project_path / "5. results" / "plots" / "cnn_cm.png")
plt.show()

print("\nConfusion Matrix: ")
print(cm)
print("\nClassification Report: ")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Bird","Drone"]
))

report = classification_report(
    y_true, y_pred, 
    target_names=["Bird","Drone"]
)
print("\nClassification Report:\n")
print(report)

report_path = project_path / "5. results" / "metrics"
report_path.mkdir(exist_ok=True)
with open(report_path / "cnn_classification_report.txt", "w") as f:
    f.write(report)