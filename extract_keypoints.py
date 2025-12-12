import cv2
import mediapipe as mp
import numpy as np
import os

DATA_DIR = "keypoints_dataset"
os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

def extract_keypoints(hand_landmarks):
    keypoints = []
    for lm in hand_landmarks.landmark:
        keypoints.append(lm.x)
        keypoints.append(lm.y)
        keypoints.append(lm.z)
    return np.array(keypoints)

def collect(word):
    save_path = os.path.join(DATA_DIR, word)
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    print(f"Collecting keypoints for: {word}")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            keypoints = extract_keypoints(hand)
            np.save(os.path.join(save_path, f"{count}.npy"), keypoints)
            count += 1

            cv2.putText(frame, f"Saved: {count}", (10,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Collect", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 200:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    WORD = input("Enter word to collect: ")
    collect(WORD)
