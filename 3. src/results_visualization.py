import matplotlib.pyplot as plt
import pickle
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent
result_path = project_path / "5. results"
plot_path = result_path / "plots"

with open(result_path / "mobilenet_history.pkl", "rb") as f:
    history = pickle.load(f)

# Plot Accuracy
plt.figure(figsize = (8,5))
plt.plot(history["accuracy"], label= "Training Accuracy")
plt.plot(history["val_accuracy"], label = "Validation Accuracy")
plt.title("MobileNetV2 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig(plot_path / "mobilenet_accuracy.png")

# Plot Loss
plt.figure(figsize= (8,5))
plt.plot(history["loss"], label= "Training Loss")
plt.plot(history["val_loss"], label = "Validation Loss")
plt.title("MobileNetV2 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig(plot_path / "mobilenet_loss.png")

with open(result_path / "cnn_history.pkl", "rb") as f:
    cnn_history = pickle.load(f)

plt.figure(figsize=(8,5))
plt.plot(cnn_history["accuracy"], label= "Training Accuracy")
plt.plot(cnn_history["val_accuracy"], label= "Validation Accuracy")
plt.title("Custom CNN - Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(plot_path / "cnn_accuracy.png")

plt.figure(figsize=(8,5))
plt.plot(cnn_history["loss"], label= "Trainng Loss")
plt.plot(cnn_history["val_loss"], label= "Validation Loss")
plt.title("Custom CNN - Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(plot_path / "cnn_loss.png")