# ===================================================================
# SignAR - Keypoints Realtime (Ultra UI Version - Video Left + Text Right)
# ===================================================================

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import queue
import json
import time

# ============================================================
# LOAD MODEL & CLASSES
# ============================================================

MODEL_FILE = "keypoints_model.h5"
CLASSES_FILE = "keypoints_classes.json"

print("[INFO] Loading model...")
model = tf.keras.models.load_model(MODEL_FILE)

with open(CLASSES_FILE, "r") as f:
    classes = json.load(f)

print("[INFO] Classes loaded:", classes)


# ============================================================
# SAFE TTS ENGINE
# ============================================================

import pyttsx3

class TTSWorker:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 170)
        voices = self.engine.getProperty("voices")
        self.engine.setProperty("voice", voices[2].id)
        self.q = queue.Queue()
        self.stop_flag = False
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        print("[TTS] Worker started.")
        while not self.stop_flag:
            try:
                text = self.q.get(timeout=0.1)
                self.engine.say(text)
                self.engine.runAndWait()
                self.q.task_done()
            except:
                pass

    def speak(self, text):
        if text.strip():
            self.q.put(text)

    def stop(self):
        self.stop_flag = True


tts = TTSWorker()

# ============================================================
# MEDIAPIPE HANDS
# ============================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)


def extract_keypoints_from_frame(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None, None
    lm = result.multi_hand_landmarks[0]

    pts = []
    for p in lm.landmark:
        pts.extend([p.x, p.y, p.z])

    return np.array(pts), lm


# ============================================================
# TKINTER UI (Dark Neon)
# ============================================================

root = tk.Tk()
root.title("SignAR – Keypoints Realtime (Ultra UI)")
root.geometry("1350x780")
root.configure(bg="#000000")

# Split layout
main_frame = tk.Frame(root, bg="#000")
main_frame.pack(fill="both", expand=True)

left_frame = tk.Frame(main_frame, bg="#000")
left_frame.pack(side="left", padx=20, pady=20)

right_frame = tk.Frame(main_frame, bg="#000")
right_frame.pack(side="right", padx=20, pady=20)


# ==== VIDEO FRAME (LEFT) ====
video_border = tk.Frame(left_frame, bg="#0ff", bd=5, relief="ridge")
video_border.pack()

lbl_video = tk.Label(video_border, bg="black", width=520, height=380)
lbl_video.pack()


# ==== TEXT + CONTROLS (RIGHT) ====
word_var = tk.StringVar(value="WORD:")
lbl_word = tk.Label(right_frame, textvariable=word_var,
                    font=("Arial", 28, "bold"),
                    fg="#ffff00", bg="#000")
lbl_word.pack(pady=10)

sentence_var = tk.StringVar(value="SENTENCE:")
lbl_sentence = tk.Label(right_frame, textvariable=sentence_var,
                        font=("Arial", 22),
                        fg="#00ffff", bg="#000",
                        justify="left", wraplength=500)
lbl_sentence.pack(pady=10)


# Rounded neon button
def neon_button(parent, text, command):
    return tk.Button(parent, text=text, command=command,
                     font=("Arial", 16, "bold"),
                     bg="#00ffaa", fg="#000",
                     bd=0, relief="flat",
                     highlightbackground="#00ffcc",
                     activebackground="#00ffcc",
                     padx=20, pady=10)


# ==== SPEAK BUTTON ====
def speak_final_sentence():
    tts.speak(grammar(sentence))

btn_speak = neon_button(right_frame, "🔊 SPEAK FINAL SENTENCE", speak_final_sentence)
btn_speak.pack(pady=20)


# ==== EMOJI PANEL ====
emoji_var = tk.StringVar(value="🙂 Neutral")
lbl_emoji = tk.Label(right_frame, textvariable=emoji_var,
                     font=("Arial", 28),
                     fg="#ff00ff", bg="#000")
lbl_emoji.pack(pady=30)


# ============================================================
# LOGIC VARIABLES
# ============================================================

sentence = []
stable_word = ""
stable_count = 0
STABLE_FRAMES = 45   # 3 seconds


# ============================================================
# GRAMMAR + EMOJI
# ============================================================

def grammar(words):
    s = " ".join(words)

    s = s.replace("AM NEED", "I NEED")
    s = s.replace("AM WANT", "I WANT")
    s = s.replace("AM HAPPY", "I AM HAPPY")
    s = s.replace("AM SAD", "I AM SAD")
    if s.startswith("AM "):
        s = "I " + s[3:]

    return s


def update_sentence():
    global emoji_var

    txt = grammar(sentence)

    # split lines
    tokens = txt.split()
    lines = []
    for i in range(0, len(tokens), 4):
        lines.append(" ".join(tokens[i:i+4]))

    final = "SENTENCE:\n" + "\n".join(lines)
    sentence_var.set(final)

    # EMOJI DETECTION
    if "HAPPY" in txt:
        emoji_var.set("😊 Happy")
    elif "SAD" in txt:
        emoji_var.set("😢 Sad")
    elif "HELP" in txt:
        emoji_var.set("🆘 Help")
    elif "GOOD" in txt:
        emoji_var.set("👍 Good")
    else:
        emoji_var.set("🙂 Neutral")


# ============================================================
# CAMERA DETECTION
# ============================================================

def open_any_camera():
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        time.sleep(0.2)
        if cap.isOpened():
            print(f"[CAM] Using camera index: {i}")
            return cap
    return None


cap = open_any_camera()
if cap is None:
    messagebox.showerror("Camera Error", "Cannot open webcam")
    exit()


# ============================================================
# MAIN LOOP (THREAD)
# ============================================================

def camera_loop():
    global stable_count, stable_word

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        key, hand_landmarks = extract_keypoints_from_frame(frame)
        pred_word = ""

        if key is not None:
            key = key.reshape(1, -1)
            pred = model.predict(key, verbose=0)[0]
            pred_word = classes[np.argmax(pred)]

            # Stability counter
            if pred_word == stable_word:
                stable_count += 1
            else:
                stable_word = pred_word
                stable_count = 1

            # Add word after stable 3 sec
            if stable_count >= STABLE_FRAMES:
                if len(sentence) == 0 or sentence[-1] != pred_word:
                    sentence.append(pred_word)
                    update_sentence()
                stable_count = 0

        # ------- Update UI word
        word_var.set("WORD: " + pred_word)

        # ------- AR label
        if hand_landmarks:
            h, w, _ = frame.shape
            x = int(hand_landmarks.landmark[0].x * w)
            y = int(hand_landmarks.landmark[0].y * h)
            cv2.putText(frame, pred_word, (x, y - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        # Tkinter update
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img).resize((520, 380))
        imgtk = ImageTk.PhotoImage(img)
        lbl_video.imgtk = imgtk
        lbl_video.configure(image=imgtk)

        root.update()


# Start thread
threading.Thread(target=camera_loop, daemon=True).start()

# Run UI
root.mainloop()

cap.release()
tts.stop()
print("[APP] Closed safely.")
