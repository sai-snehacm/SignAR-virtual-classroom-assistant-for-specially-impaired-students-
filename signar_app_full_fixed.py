# SignAR_Full_Final_V3_fixed.py
# Place this in the same folder as isl_full_model.h5 and classes.json
# Run: python SignAR_Full_Final_V3_fixed.py

import os
import time
import json
import threading
import queue
from collections import defaultdict, Counter

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# Optional voice input (may require pyaudio)
VOICE_INPUT_AVAILABLE = True
try:
    import speech_recognition as sr
except Exception:
    VOICE_INPUT_AVAILABLE = False

# Try TTS (pyttsx3)
TTS_AVAILABLE = True
try:
    import pyttsx3
except Exception:
    TTS_AVAILABLE = False

# ----------------------------
# CONFIG
# ----------------------------
MODEL_FILE = "isl_full_model.h5"
CLASSES_FILE = "classes.json"
SENTENCES_LOG = "detected_sentences.txt"
EXPORT_PDF_FOLDER = "exports"
STABLE_FRAMES = 15   # approximate 1s at ~15fps
SUGGESTION_WINDOW = 2

os.makedirs(EXPORT_PDF_FOLDER, exist_ok=True)

# ----------------------------
# TTS Worker (single engine, queue-based)
# This prevents "run loop already started" by running TTS in 1 background thread
# ----------------------------
class TTSManager:
    def __init__(self):
        self.queue = queue.Queue()
        self._stop = threading.Event()
        self.thread = None
        self.engine = None
        if TTS_AVAILABLE:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 170)
                self.engine.setProperty('volume', 1.0)
                voices = self.engine.getProperty('voices')
                # choose a stable voice index (if available) — fallback safe
                if voices and len(voices) > 1:
                    try:
                        # prefer David/Zira style voices if present; otherwise default
                        self.engine.setProperty('voice', voices[1].id)
                    except Exception:
                        pass
                self.thread = threading.Thread(target=self._worker, daemon=True)
                self.thread.start()
                print("TTS worker started.")
            except Exception as e:
                print("TTS init error:", e)
                self.engine = None

    def _worker(self):
        while not self._stop.is_set():
            try:
                text = self.queue.get(timeout=0.2)
            except Exception:
                continue
            try:
                if self.engine:
                    print("[TTS] Speaking queued text:", text)
                    self.engine.say(text)
                    self.engine.runAndWait()
                else:
                    print("[TTS] Engine not available, skip speak.")
            except Exception as e:
                print("TTS worker error:", e)
            finally:
                try:
                    self.queue.task_done()
                except Exception:
                    pass

    def speak(self, text):
        if not TTS_AVAILABLE or not self.engine:
            print("[TTS] Not available; would speak:", text)
            return
        if not text:
            return
        # Put text in queue
        print("[TTS] Queuing:", text)
        self.queue.put(text)

    def stop(self):
        self._stop.set()
        try:
            if self.thread:
                self.thread.join(timeout=0.5)
        except Exception:
            pass

tts = TTSManager()

def speak(text):
    # convenience wrapper
    tts.speak(text)

# ----------------------------
# Load model & classes
# ----------------------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(CLASSES_FILE):
    raise FileNotFoundError("Ensure isl_full_model.h5 and classes.json are present in project folder.")

print("Loading model (this may take a few seconds)...")
model = tf.keras.models.load_model(MODEL_FILE)
print("Model loaded.")
with open(CLASSES_FILE, "r", encoding="utf-8") as f:
    classes = json.load(f)
print("Classes:", classes)

# ----------------------------
# Mediapipe init
# ----------------------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ----------------------------
# Suggestion engine (simple)
# ----------------------------
def build_suggestion_data():
    unigram = Counter()
    bigram = defaultdict(Counter)
    if os.path.exists(SENTENCES_LOG):
        with open(SENTENCES_LOG, "r", encoding="utf-8") as fh:
            for line in fh:
                ws = line.strip().split()
                for i in range(len(ws)):
                    unigram[ws[i]] += 1
                    if i + 1 < len(ws):
                        bigram[ws[i]][ws[i+1]] += 1
    return unigram, bigram

unigram, bigram = build_suggestion_data()

def get_suggestions(last_words, top_k=5):
    if not last_words:
        return [w for w, _ in unigram.most_common(top_k)]
    last = last_words[-1]
    if last in bigram and bigram[last]:
        return [w for w, _ in bigram[last].most_common(top_k)]
    return [w for w, _ in unigram.most_common(top_k)]

# ----------------------------
# Grammar correction (simple)
# ----------------------------
def grammar_correct(words):
    s = " ".join(words).strip()
    if not s:
        return ""
    s = s.replace("AM NEED", "I NEED")
    s = s.replace("AM WANT", "I WANT")
    s = s.replace("AM HAPPY", "I AM HAPPY")
    s = s.replace("AM SAD", "I AM SAD")
    s = s.replace("AM GOOD", "I AM GOOD")
    s = s.replace("WANT WATER", "I WANT WATER")
    if s.startswith("AM "):
        s = "I " + s
    return s

# ----------------------------
# PDF export (drop unsupported chars)
# ----------------------------
def export_pdf(text, filename=None):
    if not filename:
        filename = os.path.join(EXPORT_PDF_FOLDER, f"sentence_{int(time.time())}.pdf")
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, height - 80, "SignAR - Detected Sentence")
    c.setFont("Helvetica", 14)
    lines = []
    while len(text) > 80:
        lines.append(text[:80])
        text = text[80:]
    lines.append(text)
    y = height - 120
    for ln in lines:
        safe_ln = ln.encode('latin-1', 'ignore').decode('latin-1')
        c.drawString(40, y, safe_ln)
        y -= 20
    c.save()
    return filename

# ----------------------------
# Tkinter UI
# ----------------------------
root = tk.Tk()
root.title("SignAR — Final V3 (B2 mode)")
root.geometry("1000x740")
root.configure(bg="#111")

title = tk.Label(root, text="SignAR — ISL Sentence Builder (Final V3)", font=("Arial", 18, "bold"), fg="cyan", bg="#111")
title.pack(pady=6)

top_frame = tk.Frame(root, bg="#111")
top_frame.pack(fill="x", padx=8)

video_panel = tk.Label(top_frame, bg="black")
video_panel.pack(side="left", padx=8, pady=8)

control_frame = tk.Frame(top_frame, bg="#111")
control_frame.pack(side="left", padx=8, pady=8, anchor="n")

tk.Label(control_frame, text="Camera:", fg="white", bg="#111").pack(anchor="w")
cam_choice = tk.StringVar(value="0")
cam_dropdown = ttk.Combobox(control_frame, textvariable=cam_choice, values=["0","1","2","3"], width=6)
cam_choice.set("0")
cam_dropdown.pack(anchor="w", pady=4)

stable_label = tk.Label(control_frame, text=f"Hold frames: {STABLE_FRAMES}", bg="#111", fg="white")
stable_label.pack(anchor="w", pady=6)

tk.Label(control_frame, text="Actions:", bg="#111", fg="white").pack(anchor="w")
btn_frame = tk.Frame(control_frame, bg="#111")
btn_frame.pack(anchor="w", pady=6)

def choose_model_file():
    p = filedialog.askopenfilename(title="Choose .h5 model", filetypes=[("Keras H5", "*.h5")])
    if p:
        global model
        try:
            model = tf.keras.models.load_model(p)
            print("Model reloaded from:", p)
            messagebox.showinfo("Loaded", "Model loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            print("Error reloading model:", e)

reload_btn = tk.Button(btn_frame, text="Load Model", command=choose_model_file, bg="orange")
reload_btn.grid(row=0, column=0, padx=4, pady=2)

def save_sent_text():
    text = grammar_correct(sentence)
    fpath = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
    if fpath:
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(text)
        messagebox.showinfo("Saved", f"Saved to {fpath}")

save_text_btn = tk.Button(btn_frame, text="Save Text", command=save_sent_text, bg="lime")
save_text_btn.grid(row=0, column=1, padx=4, pady=2)

def export_pdf_button():
    text = grammar_correct(sentence)
    fname = export_pdf(text)
    messagebox.showinfo("Exported", f"PDF saved to {fname}")

export_pdf_btn = tk.Button(btn_frame, text="Export PDF", command=export_pdf_button, bg="#8ef")
export_pdf_btn.grid(row=0, column=2, padx=4, pady=2)

def clear_sentence():
    global sentence, last_spoken_sentence
    sentence = []
    last_spoken_sentence = ""
    print("[UI] Cleared sentence")
    update_sentence_display()
    tts.speak("Cleared sentence")

clear_btn = tk.Button(btn_frame, text="Clear", command=clear_sentence, bg="red")
clear_btn.grid(row=1, column=0, padx=4, pady=2)

def speak_button_action():
    s = grammar_correct(sentence)
    if s:
        print("[UI] Speak button clicked. Will speak:", s)
        tts.speak(s)

speak_btn = tk.Button(btn_frame, text="Speak", command=speak_button_action, bg="cyan")
speak_btn.grid(row=1, column=1, padx=4, pady=2)

save_log_btn = tk.Button(btn_frame, text="Save Log", command=lambda: save_log(), bg="yellow")
save_log_btn.grid(row=1, column=2, padx=4, pady=2)

hint = tk.Label(control_frame, text="Tip: hold sign steadily until progress bar fills.", bg="#111", fg="#ddd", wraplength=220, justify="left")
hint.pack(anchor="w", pady=10)

mid_frame = tk.Frame(root, bg="#111")
mid_frame.pack(fill="x", padx=8, pady=8)

word_var = tk.StringVar(value="")
word_label = tk.Label(mid_frame, textvariable=word_var, font=("Arial", 24, "bold"), fg="#ff3333", bg="#111")
word_label.pack()

progress_bar = ttk.Progressbar(mid_frame, orient="horizontal", length=500, mode="determinate")
progress_bar.pack(pady=6)

# Sentence label (must be BEFORE suggestions)
sentence_var = tk.StringVar(value="")
sentence_display = tk.Label(root, textvariable=sentence_var, font=("Arial", 20), fg="#00ffff", bg="#111", wraplength=950, justify="left")
sentence_display.pack(pady=6)

sugg_label = tk.Label(root, text="Suggestions:", bg="#111", fg="#fff")
sugg_label.pack(anchor="w", padx=12)
sugg_frame = tk.Frame(root, bg="#111")
sugg_frame.pack(fill="x", padx=12)
sugg_buttons = []

def update_suggestions():
    for b in sugg_buttons:
        try:
            b.destroy()
        except Exception:
            pass
    sugg_buttons.clear()
    last_k = sentence[-SUGGESTION_WINDOW:] if len(sentence) >= 1 else []
    cands = get_suggestions(last_k)
    for i, w in enumerate(cands[:6]):
        b = tk.Button(sugg_frame, text=w, command=lambda ww=w: add_suggestion(ww), bg="#333", fg="white", padx=8)
        b.pack(side="left", padx=6, pady=4)
        sugg_buttons.append(b)

def add_suggestion(w):
    sentence.append(w)
    print("[UI] Suggestion added:", w)
    update_sentence_display()
    # speak full sentence (B2) when suggestion added
    full = grammar_correct(sentence)
    if full and full != last_spoken_sentence:
        print("[UI] Speaking full after suggestion:", full)
        tts.speak(full)
        set_last_spoken(full)
    update_suggestions()
    try:
        with open(SENTENCES_LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(sentence) + "\n")
    except Exception as e:
        print("Write log error:", e)

status = tk.Label(root, text="Status: Ready", bg="#111", fg="#ddd")
status.pack(side="bottom", pady=6)

# ----------------------------
# Sentence + stable vars
# ----------------------------
sentence = []
stable_word = ""
stable_count = 0
last_spoken_sentence = ""   # remembers last full sentence that was spoken

def set_last_spoken(s):
    global last_spoken_sentence
    last_spoken_sentence = s
    print("[STATE] last_spoken_sentence set to:", s)

def update_sentence_display():
    s = grammar_correct(sentence)
    s2 = s.replace("HAPPY", "HAPPY 😊").replace("SAD", "SAD 😢").replace("GOOD", "GOOD 👍")
    sentence_var.set("SENTENCE: " + s2 if s2 else "SENTENCE: ")
    update_suggestions()
    print("[UI] Sentence updated:", s2)

def save_log():
    try:
        with open(SENTENCES_LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(sentence) + "\n")
    except Exception as e:
        print("Write log error:", e)
    global unigram, bigram
    unigram, bigram = build_suggestion_data()
    messagebox.showinfo("Saved", "Sentence appended to log and suggestion data rebuilt.")

def tkimage_from_cv2(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img = img.resize((640, 480))
    return ImageTk.PhotoImage(img)

# ----------------------------
# Camera helper + prediction loop
# ----------------------------
stop_event = threading.Event()
cap_device_index = [None]
cap_device = None

def open_camera(index):
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    except Exception:
        cap = cv2.VideoCapture(index)
    time.sleep(0.2)
    if cap is None or not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return None
    return cap

def ui_update_frame(imgtk, pred_text, prog):
    try:
        video_panel.configure(image=imgtk)
        video_panel.image = imgtk
        word_var.set("WORD: " + (pred_text or ""))
        progress_bar.config(value=prog)
    except Exception as e:
        print("UI update error:", e)

def prediction_loop():
    global cap_device, cap_device_index, stable_count, stable_word, sentence, last_spoken_sentence

    while not stop_event.is_set():
        try:
            desired_cam = int(cam_choice.get()) if cam_choice.get().isdigit() else 0
            if cap_device is None or (cap_device is not None and cap_device_index[0] != desired_cam):
                if cap_device:
                    try:
                        cap_device.release()
                    except Exception:
                        pass
                cap_device = open_camera(desired_cam)
                cap_device_index[0] = desired_cam
                if cap_device:
                    root.after(0, lambda d=desired_cam: status.config(text=f"Status: Camera opened: {d}"))
                else:
                    root.after(0, lambda: status.config(text=f"Status: Camera {desired_cam} NOT available"))
                    time.sleep(0.5)
                    continue

            ret, frame = cap_device.read()
            if not ret:
                root.after(0, lambda: status.config(text="Status: No camera frame."))
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands_detector.process(rgb)
            pred_text = ""
            prog = 0

            if res and getattr(res, "multi_hand_landmarks", None):
                for hm in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hm, mp_hands.HAND_CONNECTIONS)
                    x_vals = [lm.x for lm in hm.landmark]
                    y_vals = [lm.y for lm in hm.landmark]
                    x1 = int(min(x_vals) * w) - 40
                    y1 = int(min(y_vals) * h) - 40
                    x2 = int(max(x_vals) * w) + 40
                    y2 = int(max(y_vals) * h) + 40
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        try:
                            im = cv2.resize(crop, (224, 224)) / 255.0
                            im = np.expand_dims(im, 0)
                            pred = model.predict(im, verbose=0)[0]
                            idx = int(np.argmax(pred))
                            pred_text = classes[idx]
                        except Exception as e:
                            print("Prediction error:", e)

                    # stability logic
                    if pred_text == stable_word:
                        stable_count += 1
                    else:
                        stable_word = pred_text
                        stable_count = 1

                    prog = min(100, int((stable_count / STABLE_FRAMES) * 100))

                    # when stable long enough -> add once
                    if stable_count >= STABLE_FRAMES:
                        if pred_text and (len(sentence) == 0 or sentence[-1] != pred_text):
                            sentence.append(pred_text)
                            print("[PRED] Added word to sentence:", pred_text)
                            # B2: speak full sentence only when new unique word added
                            full = grammar_correct(sentence)
                            print("[PRED] Full sentence now:", full)
                            if full and full != last_spoken_sentence:
                                print("[PRED] Speaking full sentence (B2):", full)
                                tts.speak(full)
                                set_last_spoken(full)
                            try:
                                with open(SENTENCES_LOG, "a", encoding="utf-8") as fh:
                                    fh.write(pred_text + "\n")
                            except Exception as e:
                                print("Write log error:", e)
                            root.after(0, update_sentence_display)
                        stable_count = 0
                        prog = 0

            imgtk = tkimage_from_cv2(frame)
            root.after(0, ui_update_frame, imgtk, pred_text, prog)

        except Exception as e:
            print("Loop exception:", e)
            time.sleep(0.1)

    if cap_device:
        try:
            cap_device.release()
        except Exception:
            pass

# start background thread
thr = threading.Thread(target=prediction_loop, daemon=True)
thr.start()

# ----------------------------
# Optional voice input (if available)
# ----------------------------
def voice_input_listen():
    if not VOICE_INPUT_AVAILABLE:
        messagebox.showwarning("Voice Input", "SpeechRecognition not available.")
        return
    r = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        r.adjust_for_ambient_noise(source, duration=0.5)
        status.config(text="Status: Listening...")
        audio = r.listen(source, phrase_time_limit=5)
    status.config(text="Status: Processing voice...")
    try:
        txt = r.recognize_google(audio)
        sentence.append(txt)
        print("[VOICE] Recognized:", txt)
        update_sentence_display()
        # speak full sentence now (B2)
        full = grammar_correct(sentence)
        if full and full != last_spoken_sentence:
            tts.speak(full)
            set_last_spoken(full)
    except Exception as e:
        messagebox.showerror("Recognition Error", str(e))
    status.config(text="Status: Ready")

voice_btn = tk.Button(control_frame, text="Voice Input", command=voice_input_listen, bg="#66f")
voice_btn.pack(pady=4)

# ----------------------------
# Close handling
# ----------------------------
def on_closing():
    print("[APP] Closing. Stopping threads.")
    stop_event.set()
    try:
        tts.stop()
    except Exception:
        pass
    time.sleep(0.2)
    try:
        if cap_device:
            cap_device.release()
    except Exception:
        pass
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)
root.mainloop()
