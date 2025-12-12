import os
import json
import time
import threading
import tkinter as tk
from tkinter import ttk
import mediapipe as mp
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image, ImageTk
import pyttsx3

model = tf.keras.models.load_model("model_keypoints.h5")
classes = json.load(open("classes.json"))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

def extract_keypoints(hand):
    pts = []
    for lm in hand.landmark:
        pts.extend([lm.x, lm.y, lm.z])
    return np.array(pts)

# ------------- TTS -------------
engine = pyttsx3.init()
engine.setProperty('rate', 170)

def speak(text):
    threading.Thread(target=lambda: engine.say(text) or engine.runAndWait(),
                     daemon=True).start()

# ------------- UI -------------
root = tk.Tk()
root.title("SignAR - Keypoint Model (Stable Version)")
root.geometry("1000x720")
root.configure(bg="#111")

sentence = []
stable_word = ""
stable_count = 0
STABLE_REQUIRED = 12

word_var = tk.StringVar()
sentence_var = tk.StringVar()

video_panel = tk.Label(root, bg="black")
video_panel.pack()

word_label = tk.Label(root, textvariable=word_var,
                      font=("Arial", 26), fg="red", bg="#111")
word_label.pack(pady=8)

sent_label = tk.Label(root, textvariable=sentence_var,
                      font=("Arial", 22), fg="cyan", bg="#111")
sent_label.pack(pady=6)

progress = ttk.Progressbar(root, length=500, mode="determinate")
progress.pack(pady=6)

# ------------- Prediction Loop -------------
def loop():
    global stable_word, stable_count

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        pred_word = ""

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            kp = extract_keypoints(hand)
            pred = model.predict(np.expand_dims(kp, 0), verbose=0)[0]
            pred_word = classes[np.argmax(pred)]

            # Stability logic
            if pred_word == stable_word:
                stable_count += 1
            else:
                stable_word = pred_word
                stable_count = 1

            progress['value'] = min(100, stable_count * (100 / STABLE_REQUIRED))

            if stable_count >= STABLE_REQUIRED:
                if len(sentence) == 0 or sentence[-1] != pred_word:
                    sentence.append(pred_word)
                    sentence_var.set(" ".join(sentence))
                    speak(" ".join(sentence))
                stable_count = 0

        imgtk = ImageTk.PhotoImage(Image.fromarray(frame))
        video_panel.imgtk = imgtk
        video_panel.configure(image=imgtk)

        word_var.set(pred_word)

        root.update_idletasks()
        root.update()

loop()
root.mainloop()
