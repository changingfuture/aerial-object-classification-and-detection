import tensorflow as tf
import pickle
from preprocessing.dataset_loader import train_ds, valid_ds
from models.cnn_model import model
from pathlib import Path
from preprocessing import dataset_augmentation

epochs = 20
model_path = Path(__file__).resolve().parent.parent / "4. models"
model_path.mkdir(exist_ok=True)
result_path= Path(__file__).resolve().parent.parent / "5. results"
result_path.mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor = "val_loss",
        patience= 5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(model_path / "best_cnn.keras"),
        monitor= "val_loss",
        save_best_only = True
    )
]

train_ds = train_ds.map(
    lambda images, labels: (
        dataset_augmentation.data_aug(images, training=True),
        labels
    )
)
history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=epochs,
    callbacks=callbacks
)

with open(result_path / "cnn_history.pkl", "wb") as f:
    pickle.dump(history.history, f)