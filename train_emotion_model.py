import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

DATASET_PATH = r"C:\Users\Sneha\OneDrive\Desktop\Project\fer2013"

train_dir = os.path.join(DATASET_PATH, "train")
val_dir  = os.path.join(DATASET_PATH, "test")

BATCH = 64
IMG_SIZE = 48

train_gen = ImageDataGenerator(rescale=1/255)
val_gen = ImageDataGenerator(rescale=1/255)

train_data = train_gen.flow_from_directory(
    train_dir, target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale", class_mode="categorical", batch_size=BATCH
)

val_data = val_gen.flow_from_directory(
    val_dir, target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale", class_mode="categorical", batch_size=BATCH
)

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(7, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_data, validation_data=val_data, epochs=20)

model.save("emotion_model.h5")

with open("emotion_labels.txt", "w") as f:
    for k, v in train_data.class_indices.items():
        f.write(f"{v}:{k}\n")

print("Model saved as emotion_model.h5")
