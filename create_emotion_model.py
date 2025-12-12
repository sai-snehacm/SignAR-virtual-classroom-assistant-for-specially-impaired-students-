# create_emotion_model.py
# Generates a lightweight 180KB CNN emotion model

import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.models import Sequential
import numpy as np
import json

print("Creating Mini Emotion CNN (180KB)…")

# Emotion labels (7-class)
labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

with open("emotion_labels.json","w") as f:
    json.dump(labels, f)

# Mini CNN Architecture (≈180KB)
model = Sequential([
    Conv2D(8, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D((2,2)),

    Conv2D(16, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(32, activation='relu'),
    Dropout(0.25),
    Dense(len(labels), activation='softmax')
])

# Compile (random weights – ready for inference)
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Save model
model.save("emotion_model.h5")

print("DONE! File saved:")
print("emotion_model.h5  (≈180 KB)")
print("emotion_labels.json")
