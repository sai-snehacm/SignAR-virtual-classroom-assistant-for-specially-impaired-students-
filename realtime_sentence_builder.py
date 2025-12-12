import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import time
import pyttsx3
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk


# ======================================================
# TEXT TO SPEECH ENGINE (LOUD + CLEAN)
# ======================================================
engine = pyttsx3.init()
engine.setProperty('volume', 1.0)
engine.setProperty('rate', 170)
voices = engine.getProperty('voices')
engine.setProperty('voice', voices[1].id)  # female


def speak(text):
    engine.say(text)
    engine.runAndWait()


# ======================================================
# EMOJI MAPPING
# ======================================================
emoji_map = {
    "HAPPY": "😊",
    "SAD": "😢",
    "GOOD": "👍",
    "HELP": "🆘",
    "YOU": "👉",
    "ME": "🙋",
}


def add_emoji(word):
    return word + " " + emoji_map.get(word, "")


# ======================================================
# GRAMMAR CORRECTION
# ======================================================
def correct_sentence(words):
    s = " ".join(words)

    s = s.replace("AM NEED", "I NEED")
    s = s.replace("AM WANT", "I WANT")
    s = s.replace("AM HAPPY", "I AM HAPPY")
    s = s.replace("AM SAD", "I AM SAD")
    s = s.replace("AM GOOD", "I AM GOOD")
    s = s.replace("AM HELP", "HELP ME")

    s = s.replace("I AM AM", "I AM")

    return s


# ======================================================
# LOAD MODEL & CLASSES
# ======================================================
model = tf.keras.models.load_model("isl_full_model.h5")
with open("classes.json") as f:
    classes = json.load(f)

print("🔥 Model Loaded")
print("🔥 Classes:", classes)


# ======================================================
# MEDIAPIPE
# ======================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

STABLE_FRAMES = 15
stable_word = ""
stable_count = 0
sentence = []


# ======================================================
# GUI WINDOW
# ======================================================
window = tk.Tk()
window.title("SignAR – ISL Sentence Builder")
window.geometry("940x720")
window.configure(bg="#111")

title_label = tk.Label(window, text="ISL Sentence Builder", font=("Arial", 24, "bold"),
                       bg="#111", fg="cyan")
title_label.pack(pady=10)

video_label = tk.Label(window, bg="#000")
video_label.pack()

word_label = tk.Label(window, text="WORD: ", font=("Arial", 20, "bold"),
                      bg="#111", fg="yellow")
word_label.pack(pady=10)

sentence_label = tk.Label(window, text="", font=("Arial", 18),
                          bg="#111", fg="white", wraplength=900)
sentence_label.pack(pady=10)

progress = ttk.Progressbar(window, orient="horizontal", length=400, mode="determinate")
progress.pack(pady=10)


# ======================================================
# SAVE SENTENCE
# ======================================================
def save_sentence():
    text = correct_sentence(sentence)
    with open("detected_sentences.txt", "a") as f:
        f.write(text + "\n")
    print("💾 Sentence saved!")


save_btn = tk.Button(window, text="Save Sentence", command=save_sentence,
                     font=("Arial", 14), bg="lime", fg="black")
save_btn.pack(pady=5)


# ======================================================
# CAMERA + PREDICTION LOOP
# ======================================================
cap = cv2.VideoCapture(0)


def update_frame():
    global stable_word, stable_count, sentence

    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction_text = ""

    if result.multi_hand_landmarks:
        for handLMs in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, handLMs, mp_hands.HAND_CONNECTIONS)

            x_vals = [lm.x for lm in handLMs.landmark]
            y_vals = [lm.y for lm in handLMs.landmark]

            x1 = int(min(x_vals) * w) - 40
            y1 = int(min(y_vals) * h) - 40
            x2 = int(max(x_vals) * w) + 40
            y2 = int(max(y_vals) * h) + 40

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = frame[y1:y2, x1:x2]

            if crop.size > 0:
                img = cv2.resize(crop, (224, 224)) / 255.0
                img = np.expand_dims(img, axis=0)

                pred = model.predict(img, verbose=0)[0]
                prediction_text = classes[np.argmax(pred)]

            if prediction_text == stable_word:
                stable_count += 1
            else:
                stable_word = prediction_text
                stable_count = 1

            progress['value'] = (stable_count / STABLE_FRAMES) * 100

            if stable_count >= STABLE_FRAMES:
                word_final = add_emoji(prediction_text)
                if len(sentence) == 0 or sentence[-1] != word_final:
                    sentence.append(word_final)
                    speak(prediction_text)
                    print("✔ ADDED:", prediction_text)
                stable_count = 0

    word_label.config(text=f"WORD: {prediction_text}")

    corrected = correct_sentence(sentence)
    sentence_label.config(text="SENTENCE: " + corrected)

    img = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    video_label.imgtk = img
    video_label.configure(image=img)

    window.after(10, update_frame)


update_frame()
window.mainloop()

cap.release()
cv2.destroyAllWindows()
