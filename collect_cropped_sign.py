import cv2
import mediapipe as mp
import os
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

word = input("Enter word name: ").strip().upper()
save_path = f"dataset_cropped/{word}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
total = 50

print("\nStarting in 3 seconds...")
time.sleep(3)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            handLM = result.multi_hand_landmarks[0]

            # Collect points
            x_vals = [lm.x for lm in handLM.landmark]
            y_vals = [lm.y for lm in handLM.landmark]

            # 🔥 BIGGER BOUNDING BOX (for full hand)
            padding = 80  # increased from 30 → 80

            x1 = int(min(x_vals) * w) - padding
            y1 = int(min(y_vals) * h) - padding
            x2 = int(max(x_vals) * w) + padding
            y2 = int(max(y_vals) * h) + padding

            # Clamp within frame
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            cropped = frame[y1:y2, x1:x2]

            # Only save if crop is valid
            if cropped.size > 0 and count < total:
                filename = f"{save_path}/{word}_{count}.jpg"
                cv2.imwrite(filename, cropped)
                count += 1
                time.sleep(0.1)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw landmarks
            mp_drawing.draw_landmarks(frame, handLM, mp_hands.HAND_CONNECTIONS)

            # Show cropped preview
            cv2.imshow("Cropped Hand", cropped)

        # Show progress
        cv2.putText(frame, f"Capturing {word}: {count}/{total}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Full Frame", frame)

        if count >= total:
            print("DONE capturing cropped images!")
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
