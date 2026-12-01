import tensorflow as tf
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent.parent
dataset_path = project_path / "1. dataset"
img_size= (224,224)
batch_size = 32 
print("Dataset Path: ", dataset_path)
print("Dataset exists: ",dataset_path.exists())

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "train",
    image_size = img_size,
    batch_size = batch_size
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "valid",
    image_size = img_size,
    batch_size= batch_size,
    shuffle= False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "test",
    image_size = img_size,
    batch_size=batch_size,
    shuffle= False
)

print("\nClasses: ", train_ds.class_names)
print("Training Batches: ", len(train_ds))
print("Validation Batches: ",len(valid_ds))
print("Testing Batches: ", len(test_ds))

train_ds = train_ds.map(lambda x, y : (x/255.0, y))
valid_ds =  valid_ds.map(lambda x,y: (x / 255.0, y))
test_ds = test_ds.map(lambda x,y : (x/255.0, y))

images, labels = next(iter(train_ds))
print("Image Shape: ",images.shape)
print("Min: ", images.numpy().min())
print("Max: ", images.numpy().max())