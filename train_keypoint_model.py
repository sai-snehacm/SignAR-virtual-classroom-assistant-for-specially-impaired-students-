import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import json

DATASET = "keypoints_dataset"
MODEL_OUT = "keypoints_model.h5"
CLASSES_OUT = "keypoints_classes.json"

# Collect all folders (words)
words = sorted(os.listdir(DATASET))

X = []
y = []

print("Loading dataset...")

for idx, word in enumerate(words):
    folder = os.path.join(DATASET, word)
    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):
        if file.endswith(".npy"):
            arr = np.load(os.path.join(folder, file))
            X.append(arr)
            y.append(idx)

X = np.array(X)
y = np.array(y)

print("Dataset loaded:")
print("Samples:", X.shape)
print("Labels:", y.shape)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True)

# Model
model = Sequential([
    Dense(256, activation="relu", input_shape=(X.shape[1],)),
    Dropout(0.2),
    Dense(128, activation="relu"),
    Dropout(0.2),
    Dense(len(words), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

print("Training started...")
history = model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_test, y_test))

model.save(MODEL_OUT)
print("Saved:", MODEL_OUT)

with open(CLASSES_OUT, "w") as f:
    json.dump(words, f)
print("Saved:", CLASSES_OUT)
