import cv2
import os
import time
import shutil

# ------------ CONFIG -------------
DATASET_DIR = "emotion_dataset"
EMOTIONS = ["happy", "sad", "angry", "neutral", "surprise"]
IMAGES_PER_CLASS = 60
# ----------------------------------

def create_folders():
    for mode in ["train", "val"]:
        for emotion in EMOTIONS:
            path = os.path.join(DATASET_DIR, mode, emotion)
            os.makedirs(path, exist_ok=True)

def split_validation(emotion):
    """Moves 20% of images from train to val folder"""
    train_path = os.path.join(DATASET_DIR, "train", emotion)
    val_path = os.path.join(DATASET_DIR, "val", emotion)

    files = os.listdir(train_path)
    count = len(files)
    val_count = int(count * 0.2)

    for f in files[:val_count]:
        shutil.move(os.path.join(train_path, f), val_path)

    print(f"Validation split done for {emotion}: {val_count} images moved.")

def capture_emotion(emotion):
    cap = cv2.VideoCapture(0)
    count = 0

    print(f"\n--- Capture: {emotion.upper()} ---")
    print("Look at the camera and show this emotion clearly.")
    print("Starting in 3 seconds...")
    time.sleep(3)

    while count < IMAGES_PER_CLASS:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Emotion: {emotion} | Image {count+1}/{IMAGES_PER_CLASS}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Capture Emotion", frame)

        img_path = os.path.join(DATASET_DIR, "train", emotion, f"{emotion}_{count}.jpg")
        cv2.imwrite(img_path, frame)
        count += 1

        time.sleep(0.1)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Captured {count} images for emotion: {emotion}")
    split_validation(emotion)

def main():
    print("SETTING UP DATASET FOLDERS...")
    create_folders()

    print("\nEmotions to capture:")
    for i, e in enumerate(EMOTIONS):
        print(f"{i+1}. {e}")

    for emotion in EMOTIONS:
        input(f"\nPress ENTER to capture emotion: {emotion.upper()}")
        capture_emotion(emotion)

    print("\n🎉 DONE! Dataset ready for training!")
    print(f"Saved inside: {DATASET_DIR}")

if __name__ == "__main__":
    main()
