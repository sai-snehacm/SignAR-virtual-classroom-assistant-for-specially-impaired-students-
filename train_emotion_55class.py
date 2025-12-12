# train_emotion_5class.py
import os
import argparse
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
import json

def build_model(img_size=(48,48), num_classes=5):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(img_size[0], img_size[1], 1)),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])
    return model


def main(args):
    data_dir = args.data
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    img_size = (48, 48)
    batch_size = 16

    # --- Augmentation (important) ---
    train_gen = ImageDataGenerator(
        rescale=1/255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=False,
    )

    val_gen = ImageDataGenerator(rescale=1/255.0)

    train_it = train_gen.flow_from_directory(
        train_dir,
        target_size=img_size,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size
    )

    val_it = val_gen.flow_from_directory(
        val_dir,
        target_size=img_size,
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size
    )

    num_classes = len(train_it.class_indices)
    print("Classes:", train_it.class_indices)

    model = build_model(img_size, num_classes)
    model.compile(optimizer=Adam(0.0008), loss="categorical_crossentropy", metrics=["accuracy"])

    print("\nTraining model...\n")
    model.fit(train_it, validation_data=val_it, epochs=args.epochs)

    # Save model
    model.save("emotion_model.h5")

    # Save labels
    with open("emotion_labels.json", "w") as f:
        json.dump(list(train_it.class_indices.keys()), f)

    print("\n🎉 DONE! Saved emotion_model.h5 and emotion_labels.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    main(args)
