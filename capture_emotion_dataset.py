import cv2
import os
import time
from shutil import move
import random

# Emotions you want to capture
EMOTIONS = ["happy", "sad", "angry", "neutral", "surprise"]

SAVE_DIR = "emotion_dataset"
TRAIN_DIR = os.path.join(SAVE_DIR, "train")
VAL_DIR = os.path.join(SAVE_DIR, "val")

# Create directories
for d in [TRAIN_DIR, VAL_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)

for emo in EMOTIONS:
    if not os.path.exists(os.path.join(TRAIN_DIR, emo)):
        os.makedirs(os.path.join(TRAIN_DIR, emo))
    if not os.path.exists(os.path.join(VAL_DIR, emo)):
        os.makedirs(os.path.join(VAL_DIR, emo))

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found!")
    exit()

IMG_PER_EMOTION = 30

def capture_for(emotion):
    print(f"\n---------- CAPTURING {emotion.upper()} ----------\n")
    print("Prepare your expression...")
    time.sleep(2)

    count = 0
    while count < IMG_PER_EMOTION:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)

        cv2.putText(frame, f"Make expression: {emotion}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

        cv2.putText(frame, f"Photo {count+1}/{IMG_PER_EMOTION}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 0), 2)

        cv2.imshow("Capture", frame)

        # Save every 3 frames (~0.1–0.2 sec)
        if cv2.waitKey(1) & 0xFF == ord('c'):
            filename = os.path.join(TRAIN_DIR, emotion, f"{emotion}_{count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")
            count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print(f"\nDone capturing {emotion}!")

def split_to_validation():
    print("\nSplitting 20% into validation folder...")

    for emo in EMOTIONS:
        files = os.listdir(os.path.join(TRAIN_DIR, emo))
        random.shuffle(files)
        val_count = int(len(files) * 0.2)

        for f in files[:val_count]:
            src = os.path.join(TRAIN_DIR, emo, f)
            dest = os.path.join(VAL_DIR, emo, f)
            move(src, dest)

    print("Split complete.")

# Main capture loop
for emo in EMOTIONS:
    print(f"\nPress ENTER to capture: {emo.upper()}")
    input()  # Wait for user
    capture_for(emo)

split_to_validation()

cap.release()
cv2.destroyAllWindows()

print("\n🎉 Dataset created successfully!")
