import tensorflow as tf

base_model= tf.keras.applications.MobileNetV2(
    input_shape = (224,224,3),
    include_top = False,
    weights= "imagenet"
)

base_model.trainable = False

model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(224,224,3)),
    tf.keras.layers.Rescaling(1./127.5, offset= -1),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.summary()
model.compile(
    optimizer= "adam",
    loss= "binary_crossentropy",
    metrics = ["accuracy"]
)