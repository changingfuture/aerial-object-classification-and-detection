
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from preprocessing.dataset_loader import test_ds

project_path = Path(__file__).resolve().parent.parent

model_path = project_path / "4. models" / "best_cnn.keras"
plot_path = project_path / "5. results" / "plots" / "misclassified"

plot_path.mkdir(parents=True, exist_ok=True)

model = tf.keras.models.load_model(model_path)

images_list = []
labels_list = []
prediction_list = []

for images, labels in test_ds:
    predictions = model(images, training=False).numpy().flatten()

    images_list.extend(images.numpy())
    labels_list.extend(labels.numpy())
    prediction_list.extend(predictions)

images_list = np.array(images_list)
labels_list = np.array(labels_list)
prediction_list = np.array(prediction_list)

prediction_labels = (prediction_list > 0.5).astype(int)

wrong_indices = np.where(labels_list != prediction_labels)[0]

print("Total Test Images:", len(labels_list))
print("Total Misclassified Images:", len(wrong_indices))

bird_to_drone = np.where(
    (labels_list == 0) & (prediction_labels == 1)
)[0]

drone_to_bird = np.where(
    (labels_list == 1) & (prediction_labels == 0)
)[0]

print("Bird predicted as Drone:", len(bird_to_drone))
print("Drone predicted as Bird:", len(drone_to_bird))


def show_misclassified(indices, title, filename):

    if len(indices) == 0:
        print("No images to display:", title)
        return

    plt.figure(figsize=(15, 10))
    plt.suptitle(title, fontsize=16)

    for i, idx in enumerate(indices[:12]):

        plt.subplot(4, 3, i + 1)
        plt.imshow(images_list[idx])

        confidence = (
            prediction_list[idx]
            if prediction_labels[idx] == 1
            else 1 - prediction_list[idx]
        )

        actual = "Bird" if labels_list[idx] == 0 else "Drone"
        predicted = "Bird" if prediction_labels[idx] == 0 else "Drone"

        plt.title(
            f"Actual: {actual}\nPredicted: {predicted} ({confidence:.2%})"
        )

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        plot_path / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


show_misclassified(
    bird_to_drone,
    "Bird Misclassified as Drone",
    "bird_to_drone.png"
)

show_misclassified(
    drone_to_bird,
    "Drone Misclassified as Bird",
    "drone_to_bird.png"
)