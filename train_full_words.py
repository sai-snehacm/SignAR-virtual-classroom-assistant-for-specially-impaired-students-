import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import json

# Load class names
with open("classes.json") as f:
    classes = json.load(f)

num_classes = len(classes)

# Data Generator
datagen = ImageDataGenerator(
    rescale=1/255.,
    validation_split=0.2
)

train = datagen.flow_from_directory(
    "dataset_cropped",
    target_size=(224, 224),
    batch_size=16,
    subset="training"
)

val = datagen.flow_from_directory(
    "dataset_cropped",
    target_size=(224, 224),
    batch_size=16,
    subset="validation"
)

# Base model
base = MobileNetV2(weights='imagenet', include_top=False)
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
output = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base.input, outputs=output)

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(train, validation_data=val, epochs=15)

# Save
model.save("isl_full_model.h5")
print("Model saved as isl_full_model.h5")
