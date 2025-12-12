import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

# Load classes
with open("classes.json") as f:
    classes = json.load(f)

num_classes = len(classes)

# Dataset folders
train_path = "dataset_cropped"

# Data generator
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
)

train_gen = datagen.flow_from_directory(
    train_path,
    target_size=(224,224),
    batch_size=16,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    train_path,
    target_size=(224,224),
    batch_size=16,
    class_mode="categorical",
    subset="validation"
)

# Model
base = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

base.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.3)(x)
output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs=base.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20
)

model.save("isl_full_model.h5")
print("\nMODEL SAVED AS isl_full_model.h5")
