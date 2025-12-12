# train_emotion_5class.py
"""
Train a tiny 5-class emotion CNN and save model + labels.
Usage:
  python train_emotion_5class.py --data /full/path/to/dataset_root
Dataset structure:
 dataset_root/
   train/
     happy/  (images)
     sad/
     angry/
     surprise/
     neutral/
   val/
     happy/
     ...
"""

import argparse, os, json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def tiny_cnn(input_shape=(48,48,1), n_classes=5):
    model = models.Sequential()
    model.add(layers.Conv2D(16, (3,3), activation='relu', input_shape=input_shape))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(32, (3,3), activation='relu'))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(48, (3,3), activation='relu'))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(n_classes, activation='softmax'))
    return model

def main(args):
    data_root = args.data
    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")

    # Parameters
    img_size=(48,48)
    batch_size=64
    epochs = args.epochs

    # Generators (grayscale)
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        shear_range=0.08,
        zoom_range=0.08,
        horizontal_flip=False,
        fill_mode='nearest'
    )
    val_gen = ImageDataGenerator(rescale=1./255)

    train_it = train_gen.flow_from_directory(train_dir, target_size=img_size, color_mode="grayscale",
                                             batch_size=batch_size, class_mode="categorical", shuffle=True)
    val_it   = val_gen.flow_from_directory(val_dir, target_size=img_size, color_mode="grayscale",
                                           batch_size=batch_size, class_mode="categorical", shuffle=False)

    # Save labels (class indices)
    labels = {v:k for k,v in train_it.class_indices.items()}  # invert mapping
    # We want deterministic order label_list = ['happy','sad',...]
    label_list = [labels[i] for i in range(len(labels))]
    print("Labels:", label_list)

    # build model
    model = tiny_cnn(input_shape=(48,48,1), n_classes=len(label_list))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    # callbacks
    ckpt = tf.keras.callbacks.ModelCheckpoint("emotion_model_5class.h5", monitor="val_loss", save_best_only=True)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

    history = model.fit(train_it, validation_data=val_it, epochs=epochs, callbacks=[ckpt, es])

    # final save (already saved by checkpoint but ensure)
    model.save("emotion_model_5class.h5")
    with open("emotion_labels.json","w",encoding="utf-8") as f:
        json.dump(label_list, f, ensure_ascii=False, indent=2)
    print("Saved emotion_model_5class.h5 and emotion_labels.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset root (with train/val folders)")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    main(args)
