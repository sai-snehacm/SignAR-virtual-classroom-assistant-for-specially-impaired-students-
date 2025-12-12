# signar_clean_ui_holdB_simpleAR.py
# SignAR — Clean UI, Hold B (Smooth Progress), Summary, Save PDF, Simple AR Overlay

import os, time, json, uuid, threading
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np

# ---------- Mediapipe ----------
import mediapipe as mp
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.6,
                       min_tracking_confidence=0.6)

# ---------- Model ----------
MODEL_FILE = "keypoints_model.h5"
CLASSES_FILE = "keypoints_classes.json"
USE_MODEL = os.path.exists(MODEL_FILE) and os.path.exists(CLASSES_FILE)

if USE_MODEL:
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_FILE)
    with open(CLASSES_FILE, "r", encoding="utf-8") as fh:
        classes = json.load(fh)
else:
    model = None
    classes = ["I", "WANT", "WATER", "BOOK", "YOU", "IS", "FOOD", "HELLO"]

# ---------- Audio (Stable WAV) ----------
import pyttsx3, pygame
pygame.mixer.init()

def speak_text(text):
    """Simple speak using pyttsx3 -> WAV -> pygame playback."""
    try:
        tmp = f"tts_{uuid.uuid4().hex}.wav"
        eng = pyttsx3.init()
        eng.setProperty("rate", 160)
        eng.save_to_file(text, tmp)
        eng.runAndWait()
        eng.stop()

        snd = pygame.mixer.Sound(tmp)
        snd.play()

        def cleanup(path):
            time.sleep(2)
            if os.path.exists(path):
                os.remove(path)

        threading.Thread(target=cleanup, args=(tmp,), daemon=True).start()
    except Exception:
        pass

# ---------- PDF Export ----------
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def save_summary_pdf(lines, filename):
    c = canvas.Canvas(filename, pagesize=letter)
    w, h = letter
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h-50, "SignAR - Session Summary")
    c.drawString(40, h-70, f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y = h - 110
    c.setFont("Helvetica", 14)

    for i, s in enumerate(lines, start=1):
        c.drawString(40, y, f"{i}. {s}")
        y -= 20
        if y < 60:
            c.showPage()
            y = h - 60

    c.save()

# ---------- Tkinter UI ----------
root = tk.Tk()
root.title("SignAR — Clean UI (Simple AR)")
root.geometry("1280x760")
root.configure(bg="black")

# Video screen
left_w = 820
video_frame = tk.Frame(root, width=left_w, height=560, bg="black")
video_frame.pack(side="left", padx=12, pady=12)
video_frame.pack_propagate(False)

video_label = tk.Label(video_frame, bg="black")
video_label.pack(fill="both", expand=True)

# Right panel
right_frame = tk.Frame(root, bg="black")
right_frame.pack(side="right", fill="both", expand=True, padx=12, pady=12)

# Sentence display
sentence_title = tk.Label(right_frame, text="Sentence:",
                          font=("Helvetica", 28, "bold"), fg="#00f0de", bg="black")
sentence_title.pack(anchor="ne", pady=(20,0))

sentence_var = tk.StringVar(value="(empty)")
sentence_label = tk.Label(right_frame, textvariable=sentence_var,
                          font=("Helvetica", 32, "bold"), fg="#00f0de",
                          bg="black", wraplength=380, justify="right")
sentence_label.pack(anchor="ne", padx=10)

# Summary
summary_title = tk.Label(right_frame, text="Summary:",
                         font=("Helvetica", 18, "bold"), fg="#ffd800", bg="black")
summary_title.pack(anchor="ne", pady=(20,0), padx=10)

summary_text = tk.Text(right_frame, width=30, height=8,
                       bg="black", fg="#ffd800", font=("Helvetica", 16), bd=0)
summary_text.pack(anchor="ne", padx=10)
summary_text.insert("1.0", "(none)")
summary_text.config(state="disabled")

# Buttons
btn_frame = tk.Frame(right_frame, bg="black")
btn_frame.pack(anchor="se", pady=12, padx=10)

add_btn = tk.Button(btn_frame, text="+ ADD SENTENCE",
                    bg="#00f0c7", fg="#001",
                    font=("Helvetica",16,"bold"), padx=12, pady=8)
add_btn.pack(side="left", padx=(0,12))

savepdf_btn = tk.Button(btn_frame, text="Save Summary as PDF",
                        bg="#ffd800", fg="#001",
                        font=("Helvetica",12,"bold"), padx=10, pady=8)
savepdf_btn.pack(side="left")

# Hold progress
hold_frame = tk.Frame(right_frame, bg="black")
hold_frame.pack(anchor="ne", pady=(10,0), padx=20)

hold_label_var = tk.StringVar(value="Hold to confirm")
hold_label = tk.Label(hold_frame, textvariable=hold_label_var,
                      font=("Helvetica",12,"bold"), fg="#ffd24d", bg="black")
hold_label.pack(anchor="e")

progress_canvas = tk.Canvas(hold_frame, width=360, height=22,
                            bg="black", highlightthickness=0)
progress_canvas.pack(anchor="e", pady=(4,0))

# ---------- Camera ----------
cap = cv2.VideoCapture(0)

latest_frame = None
current_word = ""
display_word = ""
stable_count = 0

sentence_current = []
summary_sentences = []

STABLE_FRAMES = 20
HOLD_SECONDS = 3.0
hold_start = None
hold_in_progress = False

# Refresh summary
def refresh_summary():
    summary_text.config(state="normal")
    summary_text.delete("1.0", "end")
    if not summary_sentences:
        summary_text.insert("1.0","(none)")
    else:
        for i,s in enumerate(summary_sentences,start=1):
            summary_text.insert("end", f"{i}. {s}\n")
    summary_text.config(state="disabled")

def commit_sentence():
    s = " ".join(sentence_current).strip()
    if not s:
        messagebox.showinfo("Add","No words in sentence.")
        return
    summary_sentences.append(s)
    refresh_summary()
    sentence_current.clear()
    sentence_var.set("(empty)")
    speak_text(s)

add_btn.config(command=commit_sentence)

def save_pdf():
    if not summary_sentences:
        messagebox.showinfo("Save","No summary yet.")
        return
    path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                        filetypes=[("PDF","*.pdf")])
    if not path: return
    save_summary_pdf(summary_sentences, path)
    messagebox.showinfo("Saved", f"Saved at {path}")

savepdf_btn.config(command=save_pdf)

# ---------- Simple AR Overlay ----------
def draw_ar_overlays(frame, lm):
    try:
        h, w, _ = frame.shape

        xs = [int(p.x * w) for p in lm.landmark]
        ys = [int(p.y * h) for p in lm.landmark]
        x1, x2 = max(min(xs)-15,0), min(max(xs)+15,w-1)
        y1, y2 = max(min(ys)-15,0), min(max(ys)+15,h-1)

        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,200), 2)

        # minimal landmark dots
        for p in lm.landmark[0::4]:
            cx, cy = int(p.x*w), int(p.y*h)
            cv2.circle(frame, (cx,cy), 4, (0,255,200), -1)

        # floating label
        if display_word:
            label = display_word.upper()
            tx, ty = x1, max(20, y1-10)

            cv2.putText(frame, label, (tx,ty),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,
                        (0,0,0),4,cv2.LINE_AA)
            cv2.putText(frame, label, (tx,ty),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,
                        (0,255,200),2,cv2.LINE_AA)

    except Exception:
        pass

# ---------- Prediction ----------
def extract_keypoints(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res or not res.multi_hand_landmarks:
        return None, None
    lm = res.multi_hand_landmarks[0]
    pts = []
    for p in lm.landmark:
        pts.extend([p.x,p.y,p.z])
    return np.array(pts,dtype=np.float32), lm

def predict_word(kp):
    if kp is None:
        return "", 0.0
    if model:
        out = model.predict(kp.reshape(1,-1),verbose=0)[0]
        idx = int(np.argmax(out))
        return classes[idx], float(out[idx])
    return classes[0], 1.0

# ---------- Camera Loop ----------
stop_flag = False

def camera_loop():
    global current_word, display_word, stable_count
    global hold_start, hold_in_progress

    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame = cv2.flip(frame,1)
        kp, lm = extract_keypoints(frame)
        pred, conf = predict_word(kp)

        if pred and pred == current_word:
            stable_count += 1
        else:
            current_word = pred
            stable_count = 1
            hold_start = None
            hold_in_progress = False

        if stable_count >= STABLE_FRAMES and current_word:
            display_word = current_word

            if hold_start is None:
                hold_start = time.time()
                hold_in_progress = True

            elapsed = time.time() - hold_start
            progress = min(1.0, elapsed / HOLD_SECONDS)

            if progress >= 1.0:
                sentence_current.append(current_word)
                sentence_var.set(" ".join(sentence_current))
                speak_text(current_word)

                hold_start = None
                hold_in_progress = False
                stable_count = 0
        else:
            display_word = current_word

        if lm:
            draw_ar_overlays(frame, lm)

        # bottom center word
        if display_word:
            h,w,_ = frame.shape
            cv2.putText(frame, display_word, (int(w*0.4), int(h*0.92)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0,255,200), 2, cv2.LINE_AA)

        # Tk update
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb).resize((left_w-40,560-40)))

        def update_gui(imgtk_local=imgtk):
            video_label.imgtk = imgtk_local
            video_label.configure(image=imgtk_local)

        root.after(0, update_gui)

        # update progress bar
        def update_progress():
            progress_canvas.delete("all")
            progress_canvas.create_rectangle(0,0,360,22,fill="#111",outline="#333")

            if hold_start:
                elapsed = time.time() - hold_start
                p = min(1.0, elapsed/HOLD_SECONDS)
                progress_canvas.create_rectangle(2,2,int(356*p)+2,20,fill="#00d7b8",outline="")
                hold_label_var.set(f"HOLD to confirm: {max(0,HOLD_SECONDS-elapsed):.1f}s")
            else:
                hold_label_var.set("Hold to confirm")

        root.after(0, update_progress)

        time.sleep(0.02)

cam_thread = threading.Thread(target=camera_loop,daemon=True)
cam_thread.start()

def on_close():
    global stop_flag
    stop_flag = True
    cap.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()
