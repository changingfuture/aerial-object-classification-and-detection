import tensorflow as tf
import pickle
from pathlib import Path

from preprocessing.dataset_loader import train_ds, valid_ds
from preprocessing import dataset_augmentation
from models.mobilenet_model import model

project_path = Path(__file__).resolve().parent.parent
model_path = project_path / "4. models"
model_path.mkdir(exist_ok=True)

result_path = project_path / "5. results"
result_path.mkdir(exist_ok=True)

epochs = 15

train_ds_aug = train_ds.map(
    lambda x,y: (dataset_augmentation.data_aug(x, training=True),y)
)

callbacks = [ 
    tf.keras.callbacks.EarlyStopping(
        monitor = "val_loss",
        patience= 4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(model_path / "best_mobilenet.keras"),
        monitor= "val_loss",
        save_best_only=True
    )
]

history = model.fit(
    train_ds_aug,
    validation_data = valid_ds,
    epochs=epochs,
    callbacks=callbacks
)
with open(result_path / "mobilenet_history.pkl", "wb") as f:
    pickle.dump(history.history, f)