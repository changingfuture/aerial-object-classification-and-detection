import os
import matplotlib.pyplot as plt
import random
from pathlib import Path
from PIL import Image
from collections import Counter

project_path = Path(__file__).resolve().parent.parent
dataset_path = project_path / "1. dataset"

print("Dataset Path: ", dataset_path)
print("Dataset exists: ", dataset_path.exists())
print("Dataset Contents: ", os.listdir(dataset_path))

for split in os.listdir(dataset_path):
    split_path = dataset_path / split
    print("\n", split.upper())

    for cls in os.listdir(split_path):
        cls_path = split_path / cls
        images = os.listdir(cls_path)
        print(cls, ":", len(images))

for cls in ["bird", "drone"]:
    cls_path = dataset_path / "train" / cls
    images = os.listdir(cls_path)
    samples = random.sample(images, 4)
    plt.figure(figsize=(12,4))

    for i, img in enumerate(samples): 
        img_path = cls_path / img 
        image = plt.imread(img_path)
        plt.subplot(1,4,i+1)
        plt.imshow(image)
        plt.title(cls)
        plt.axis("off")
    plt.show()

sizes = Counter()
for img_path in dataset_path.rglob("*"):
    if img_path.is_file():
        image = Image.open(img_path)
        sizes[image.size] += 1

print("\nImage Dimensions: ")
for size, count in sizes.most_common():
    print(size, ":", count)
print("\nTotal images counted: ", sum(sizes.values()))
print("Unique dimensions found: ", len(sizes))

for cls in ["bird","drone"]:
    cls_path = dataset_path / "train" / cls
    images = os.listdir(cls_path)
    samples = random.sample(images,12)
    plt.figure(figsize=(12,8))

    for i, img in enumerate(samples):
        img_path = cls_path / img
        image = plt.imread(img_path)

        plt.subplot(3,4,i+1)
        plt.imshow(image)
        plt.axis("off")
    plt.suptitle(cls.upper())
    plt.tight_layout()
    plt.show()