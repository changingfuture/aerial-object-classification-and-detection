from pathlib import Path
from collections import Counter

def check_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    print("Dataset Path:", dataset_path)
    print("Dataset Exists:", dataset_path.exists())

    if not dataset_path.exists():
        print("Dataset not found.")
        return

    image_extensions = {".jpg", ".jpeg", ".png"}
    images = [
        file for file in dataset_path.rglob("*")
        if file.suffix.lower() in image_extensions
    ]

    label_files = list(dataset_path.rglob("*.txt"))

    missing_labels = []
    empty_labels = []
    class_counts = Counter()
    total_objects = 0

    for image_path in images:
        label_path = image_path.with_suffix(".txt")

        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue

        if label_path.stat().st_size == 0:
            empty_labels.append(image_path.name)
            continue

        with open(label_path, "r") as f:
            labels = f.readlines()

        for label in labels:
            parts = label.split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            class_counts[class_id] += 1
            total_objects += 1

    print("\nDataset Summary")
    print("--------------------")
    print("Total Images:", len(images))
    print("Total Label Files:", len(label_files))
    print("Total Annotated Objects:", total_objects)
    print("Class Distribution:", class_counts)
    print("Missing Labels:", len(missing_labels))
    print("Empty Labels:", len(empty_labels))

if __name__ == "__main__":
    print("Detection Dataset Checker")