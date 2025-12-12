import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import json

print("\n==============================")
print(" LOADING FULL MODEL & CLASSES")
print("==============================")

# Load full model
model = tf.keras.models.load_model("isl_full_model.h5")
print("✔ Model loaded: isl_full_model.h5")

# Load classes
with open("classes.json") as f:
    classes = json.load(f)
print("✔ Classes loaded:", classes)
print("==============================\n")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("📷 Camera started...\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction_text = ""

    if result.multi_hand_landmarks:
        for handLMs in result.multi_hand_landmarks:

            # Get hand bounding box
            x_vals = [lm.x for lm in handLMs.landmark]
            y_vals = [lm.y for lm in handLMs.landmark]

            padding = 60  # Makes sure full hand is captured

            x1 = int(min(x_vals) * w) - padding
            y1 = int(min(y_vals) * h) - padding
            x2 = int(max(x_vals) * w) + padding
            y2 = int(max(y_vals) * h) + padding

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            hand_img = frame[y1:y2, x1:x2]

            if hand_img.size > 0:
                img = cv2.resize(hand_img, (224, 224))
                img = img / 255.0
                img = np.expand_dims(img, axis=0)

                pred = model.predict(img)[0]

                # Print probabilities in terminal
                print("\n--- Probabilities ---")
                for i, p in enumerate(pred):
                    print(f"{classes[i]}: {p:.4f}")

                index = np.argmax(pred)
                prediction_text = classes[index]

                print("➡ Prediction:", prediction_text)

            # Draw hand & box
            mp_draw.draw_landmarks(frame, handLMs, mp_hands.HAND_CONNECTIONS)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    cv2.putText(frame, prediction_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)

    cv2.imshow("ISL Full Word Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n==============================")
print(" Session Ended")
print(" Model used: isl_full_model.h5")
print(" Classes:", classes)
print("==============================")
