import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from matplotlib.patches import Rectangle
from collections import Counter

sample_path = Path(r"C:\Users\VICTUS\Downloads\Sample_Image")
print("Dataset Path:", sample_path)
print("Dataset Exists:", sample_path.exists())

images = list(sample_path.glob("*.jpg"))
print("Total Images: ", len(images))
print("First Image: ", images[0].name)

img = Image.open(images[0])
print("Image Size: ", img.size)
plt.imshow(img)
plt.axis("off")
plt.show()

label_path = images[0].with_suffix(".txt")
print("Label Path: ", label_path)
print("Label Exists: ", label_path.exists())

with open(label_path, "r") as f:
    labels = f.readlines()

print("Total Objects: ", len(labels))
print(labels[:5])

img_width, img_height = img.size
fig, ax = plt.subplots(figsize= (12,7))
ax.imshow(img)

for label in labels:
    parts = label.split()
    class_id = int(parts[0])
    center_x = float(parts[1])
    center_y = float(parts[2])
    width = float(parts[3])
    height = float(parts[4])

    x = (center_x - width / 2) * img_width
    y = (center_y - height / 2) * img_height
    w = width * img_width
    h = height * img_height

    box = Rectangle((x,y),w,h, fill=False, edgecolor= "red", linewidth=2)
    ax.add_patch(box)
    ax.text(x,y,f"Class {class_id}", color= "yellow", fontsize=10)
plt.axis("off")
plt.show()

for image_path in images[1:]:
    img = Image.open(image_path)
    img_width, img_height = img.size
    label_path = image_path.with_suffix(".txt")

    with open(label_path, "r") as f:
        labels = f.readlines()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(img)

    for label in labels:
        parts = label.split()
        class_id = int(parts[0])
        center_x = float(parts[1])
        center_y = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        x = (center_x - width / 2) * img_width
        y = (center_y - height / 2) * img_height
        w = width * img_width
        h = height * img_height

        box = Rectangle(
            (x, y), w, h,
            fill=False,
            edgecolor="red",
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, y, f"Class {class_id}", color="yellow", fontsize=9)
    ax.set_title(image_path.name)
    ax.axis("off")
    plt.show()

class_counts = Counter()
total_obj = 0
for image_path in images: 
    label_path = image_path.with_suffix(".txt")

    with open(label_path, "r") as f: 
        labels = f.readlines()

    for label in labels:
        class_id = int(label.split()[0])
        class_counts[class_id] += 1
        total_obj += 1
print("\nTotal Annotated Objects: ", total_obj)
print("Class Distribution: ", class_counts)

invalid_boxes = 0
out_of_bounds = 0

for image_path in images: 
    label_path = image_path.with_suffix(".txt")

    with open(label_path, "r") as f:
        labels = f.readlines()

    for label in labels:
        parts = label.split()
        class_id= int(parts[0])
        center_x= float(parts[1])
        center_y= float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        if width <= 0 or height <= 0:
            invalid_boxes += 1

        x1 = center_x - width/2
        y1 = center_y - height/2
        x2 = center_x + width/2
        y2 = center_y + height/2

        if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
            out_of_bounds += 1
print("Invalid Boxes: ", invalid_boxes)
print("Out-of-Bounds Boxes: ", out_of_bounds)

missing_labels = []
empty_labels = []

for image_path in images:
    label_path = image_path.with_suffix(".txt")

    if not label_path.exists():
        missing_labels.append(image_path.name)

    elif label_path.stat().st_size == 0:
        empty_labels.append(image_path.name)
print("Missing Labels: ", missing_labels)
print("Empty Labels: ", empty_labels)