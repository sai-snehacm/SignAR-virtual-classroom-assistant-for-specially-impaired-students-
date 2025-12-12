# signar_with_emotion_updated.py
# ORIGINAL SignAR (accurate prediction) + NEW NON-FREEZING TTS + Emotion

import os
import time
import json
import uuid
import threading
import traceback
from queue import Queue

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import mediapipe as mp
import pyttsx3
import winsound
import tensorflow as tf

# ---------------- Config ----------------
MODEL_FILE = "keypoints_model.h5"
CLASSES_FILE = "keypoints_classes.json"
EMOTION_MODEL_FILE = "emotion_model.h5"
EMOTION_LABELS_FILE = "emotion_labels.txt"
EXPORT_FOLDER = "exports"
os.makedirs(EXPORT_FOLDER, exist_ok=True)

# UI Sizes
CAM_W, CAM_H = 800, 520
REFRESH_MS = 33  # ~30 FPS

# Stability config
HOLD_SECONDS = 3     # Instead of frame-based — TIME-based
STABLE_FRAMES = 20   # kept but unused (legacy – safe to keep)

# Emotion config
EMOTION_IMG_SIZE = 48
EMOTION_FREQUENCY = 10


# ----------------- Load Main Models -----------------
print("[INFO] Loading sign model...")
model = tf.keras.models.load_model(MODEL_FILE)
with open(CLASSES_FILE, "r", encoding="utf-8") as fh:
    classes = json.load(fh)
print("[INFO] Classes Loaded:", len(classes))

# Load Emotion Model
emotion_model = None
emotion_labels = {}

if os.path.exists(EMOTION_MODEL_FILE) and os.path.exists(EMOTION_LABELS_FILE):
    try:
        print("[INFO] Loading emotion model...")
        emotion_model = tf.keras.models.load_model(EMOTION_MODEL_FILE)

        with open(EMOTION_LABELS_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                if ":" in line:
                    idx, lab = line.strip().split(":", 1)
                    emotion_labels[int(idx)] = lab
        print("[INFO] Emotion labels:", emotion_labels)
    except Exception as e:
        print("[WARN] Could not load emotion model:", e)


# ----------------- Mediapipe Hands -----------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Haar Cascade for face
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ----------------- UPDATED: NON-FREEZING TTS -----------------
class SimpleTTS:
    """TTS Queue system (never blocks UI)."""

    def __init__(self, voice_index=0, rate=170):
        import queue
        self.engine = pyttsx3.init()

        # Voice selection
        try:
            voices = self.engine.getProperty("voices")
            if voices and len(voices) > voice_index:
                self.engine.setProperty("voice", voices[voice_index].id)
        except:
            pass

        self.engine.setProperty("rate", rate)

        # Queue + lock + worker
        self._q = queue.Queue()
        self._lock = threading.Lock()
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def _synth_to_wav(self, text, path):
        """Generate WAV WITHOUT blocking main thread."""
        with self._lock:
            try:
                self.engine.save_to_file(text, path)
                self.engine.runAndWait()
                return True, None
            except Exception as e:
                return False, str(e)

    def speak_async(self, text):
        """Queue speech text."""
        if not text.strip():
            return False
        self._q.put(("speak", text))
        return True

    def speak_blocking(self, text):
        """Used only for Speak Final — runs in separate thread."""
        tmp = os.path.join(EXPORT_FOLDER, f"{uuid.uuid4().hex}.wav")
        ok, err = self._synth_to_wav(text, tmp)
        if ok:
            winsound.PlaySound(tmp, winsound.SND_FILENAME)
        try:
            os.remove(tmp)
        except:
            pass

    def save_wav(self, text, path):
        base, ext = os.path.splitext(path)
        if ext.lower() != ".wav":
            path = base + ".wav"
        ok, err = self._synth_to_wav(text, path)
        return ok, err, path

    def _worker_loop(self):
        """Background speech worker."""
        while True:
            task, text = self._q.get()
            tmp = os.path.join(EXPORT_FOLDER, f"{uuid.uuid4().hex}.wav")

            ok, err = self._synth_to_wav(text, tmp)
            if ok:
                try:
                    winsound.PlaySound(tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)
                except:
                    pass

                # cleanup
                def cleanup(p):
                    time.sleep(5)
                    try:
                        os.remove(p)
                    except:
                        pass

                threading.Thread(target=cleanup, args=(tmp,), daemon=True).start()

            self._q.task_done()


tts = SimpleTTS()


# ----------------- Keypoint Extraction -----------------
def extract_keypoints(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands_detector.process(rgb)

    if not res or not res.multi_hand_landmarks:
        return None, None

    lm = res.multi_hand_landmarks[0]
    arr = []

    for p in lm.landmark:
        arr.extend([p.x, p.y, p.z])

    return np.array(arr, dtype=np.float32), lm


# ----------------- Emotion Detection -----------------
def detect_emotion_on_frame(frame_bgr):
    if emotion_model is None:
        return None, None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    if len(faces) == 0:
        return None, None

    # Largest face = primary
    faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
    x, y, w, h = faces[0]

    try:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (EMOTION_IMG_SIZE, EMOTION_IMG_SIZE))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        pred = emotion_model.predict(face, verbose=0)[0]
        emo = emotion_labels.get(int(np.argmax(pred)), None)
        return emo, (x, y, w, h)

    except:
        return None, (x, y, w, h)


# ----------------- Camera Thread -----------------
class CameraWorker(threading.Thread):
    def __init__(self, index=0):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.lock = threading.Lock()
        self.running = True
        self.latest = None

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                with self.lock:
                    self.latest = frame
            time.sleep(0.01)

    def get(self):
        with self.lock:
            if self.latest is None:
                return None
            return self.latest.copy()

    def stop(self):
        self.running = False
        self.cap.release()

# ----------------- Main Application UI -----------------
class SignARApp:
    def __init__(self, root):
        self.root = root
        root.title("SignAR — Real-Time Sign + Emotion")

        # ---------------- Left Camera Panel ----------------
        self.left_frame = tk.Frame(root, bg="#101010")
        self.left_frame.pack(side="left", padx=12, pady=12)

        self.cam_border = tk.Frame(self.left_frame, bg="#202020", bd=6)
        self.cam_border.pack()

        self.cam_label = tk.Label(self.cam_border, bg="black")
        self.cam_label.pack()

        # ---------------- Right Side Panel ----------------
        self.right_frame = tk.Frame(root, width=360, bg="#0b0b0b")
        self.right_frame.pack(side="right", fill="y", padx=12, pady=12)

        title = tk.Label(
            self.right_frame,
            text="SignAR — Sentence Builder",
            font=("Helvetica", 18, "bold"),
            fg="#ffffff", bg="#0b0b0b"
        )
        title.pack(anchor="nw", pady=(6,12))

        # Current Sentence
        lbl_cur = tk.Label(self.right_frame, text="Current Sentence:", fg="#9fffdc", bg="#0b0b0b")
        lbl_cur.pack(anchor="nw")

        self.cur_sentence_var = tk.StringVar(value="(empty)")
        self.lbl_current = tk.Label(
            self.right_frame,
            textvariable=self.cur_sentence_var,
            font=("Helvetica", 16),
            fg="#00ffd6", bg="#0b0b0b",
            wraplength=320, justify="left"
        )
        self.lbl_current.pack(anchor="nw", pady=(4,12))

        # Buttons
        self.btn_commit = tk.Button(
            self.right_frame,
            text="Next Sentence (Commit)",
            command=self.commit_sentence,
            bg="#07b3a8", fg="#001",
            width=28, height=2
        )
        self.btn_commit.pack(pady=(4,8))

        self.btn_speak_current = tk.Button(
            self.right_frame,
            text="🔊 Speak Current",
            command=self.speak_current,
            bg="#dbeaf3", width=28, height=2
        )
        self.btn_speak_current.pack(pady=(4,8))

        self.btn_speak_final = tk.Button(
            self.right_frame,
            text="🔊 Speak Final",
            command=self.speak_final,
            bg="#7fb8ff", width=28, height=2
        )
        self.btn_speak_final.pack(pady=(4,8))

        self.btn_save_wav = tk.Button(
            self.right_frame,
            text="💾 Save WAV",
            command=self.save_wav_dialog,
            bg="#ffd25b", width=28, height=2
        )
        self.btn_save_wav.pack(pady=(4,12))

        # Emotion Speaking Toggle
        self.speak_emotion_var = tk.BooleanVar(value=False)
        self.chk_speak_emotion = tk.Checkbutton(
            self.right_frame,
            text="Speak Emotion",
            variable=self.speak_emotion_var,
            bg="#0b0b0b", fg="#fff",
            selectcolor="#0b0b0b"
        )
        self.chk_speak_emotion.pack(anchor="nw", pady=(4,8))

        # Summary Box
        lbl_sum = tk.Label(
            self.right_frame,
            text="Session Summary (Committed):",
            fg="#cfeff0", bg="#0b0b0b"
        )
        lbl_sum.pack(anchor="nw", pady=(8,4))

        self.summary_text = tk.Text(
            self.right_frame,
            height=12, width=40,
            bg="#0b0b0b", fg="#fff",
            bd=0
        )
        self.summary_text.pack(anchor="nw", pady=(2,6))
        self.summary_text.insert("1.0", "(none)\n")
        self.summary_text.config(state="disabled")

        # Status Line
        self.status_var = tk.StringVar(value="STATUS: Ready")
        self.status_label = tk.Label(
            self.right_frame,
            textvariable=self.status_var,
            fg="#ffffff", bg="#0b0b0b"
        )
        self.status_label.pack(anchor="sw", pady=(12,2))

        # ---------------- Internal State ----------------
        self.sentence_current = []
        self.committed_sentences = []
        self.session_events = []

        self.lock = threading.Lock()

        # Sign stability (time-based)
        self.stable_word = ""
        self.hold_started = None               # timestamp of when sign became stable
        self.last_word_added_time = 0

        # Emotion State
        self.frame_counter = 0
        self.current_emotion = None
        self.current_face_box = None
        self.last_spoken_emotion = None

        # Camera Worker Thread
        self.cam_worker = CameraWorker(0)
        self.cam_worker.start()

        self._imgtk = None
        self.root.after(REFRESH_MS, self.update_frame)

    # ------------------- BUTTON ACTIONS -------------------
    def commit_sentence(self):
        if not self.sentence_current:
            messagebox.showinfo("Commit", "No words to commit.")
            return

        with self.lock:
            full = " ".join(self.sentence_current)
            self.committed_sentences.append(full)
            self.sentence_current = []
            self.cur_sentence_var.set("(empty)")
            self._update_summary()

        tts.speak_async("Line committed")

    def speak_current(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Speak", "No sentence to speak.")
                return
            txt = " ".join(self.sentence_current)

        tts.speak_async(txt)

    def speak_final(self):
        with self.lock:
            lines = self.committed_sentences.copy()
            if self.sentence_current:
                lines.append(" ".join(self.sentence_current))

        if not lines:
            messagebox.showinfo("Speak", "Nothing to speak.")
            return

        full = " . ".join(lines)

        threading.Thread(
            target=lambda: tts.speak_blocking(full),
            daemon=True
        ).start()

    def save_wav_dialog(self):
        with self.lock:
            lines = self.committed_sentences.copy()
            if self.sentence_current:
                lines.append(" ".join(self.sentence_current))

        if not lines:
            messagebox.showinfo("Save", "Nothing to save.")
            return

        full = " . ".join(lines)

        path = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV files","*.wav")]
        )
        if not path:
            return

        ok, err, out = tts.save_wav(full, path)
        if ok:
            messagebox.showinfo("Saved", f"Saved to: {out}")
        else:
            messagebox.showerror("Error", err)

    def _update_summary(self):
        self.summary_text.config(state="normal")
        self.summary_text.delete("1.0", "end")

        if not self.committed_sentences:
            self.summary_text.insert("1.0", "(none)\n")
        else:
            for i, s in enumerate(self.committed_sentences, 1):
                self.summary_text.insert("end", f"{i}. {s}\n")

        self.summary_text.config(state="disabled")

    # ------------------- REAL-TIME LOOP -------------------
    def update_frame(self):
        try:
            frame = self.cam_worker.get()
            if frame is None:
                self.root.after(REFRESH_MS, self.update_frame)
                return

            latest = frame.copy()

            # -------- Extract keypoints --------
            key, lm = extract_keypoints(latest)
            pred_word = ""
            hand_present = False

            if key is not None:
                hand_present = True
                try:
                    x_in = key.reshape(1, -1)
                    pred = model.predict(x_in, verbose=0)[0]
                    idx = int(np.argmax(pred))
                    pred_word = classes[idx]
                except:
                    pred_word = ""

                # -------- TIME-BASED STABILITY --------
                now = time.time()

                if pred_word != "" and pred_word == self.stable_word:
                    # continuing same sign
                    pass
                else:
                    # new sign OR empty
                    self.stable_word = pred_word
                    self.hold_started = now

                # how long same word has been stable?
                if pred_word != "":
                    elapsed = now - self.hold_started
                else:
                    elapsed = 0

                # Display hold time
                remaining = HOLD_SECONDS - elapsed
                if pred_word != "":
                    if remaining > 0:
                        self.hold_text = f"HOLD: {int(max(0, remaining))}s"
                    else:
                        self.hold_text = "CONFIRMING..."
                else:
                    self.hold_text = ""

                # -------- CONFIRM WORD --------
                if pred_word != "" and elapsed >= HOLD_SECONDS:
                    with self.lock:
                        if not self.sentence_current or self.sentence_current[-1] != pred_word:
                            self.sentence_current.append(pred_word)
                            self.cur_sentence_var.set(" ".join(self.sentence_current))
                            self.last_word_added_time = time.time()
                            tts.speak_async(pred_word)

                    # Reset for next word
                    self.stable_word = ""
                    self.hold_started = None

            else:
                # No hand
                pred_word = ""
                self.stable_word = ""
                self.hold_started = None
                self.hold_text = ""

            # -------- EMOTION DETECTION --------
            self.frame_counter += 1
            if self.frame_counter % EMOTION_FREQUENCY == 0:
                emo, box = detect_emotion_on_frame(latest)
                if emo:
                    self.current_emotion = emo
                    self.current_face_box = box

                    if self.speak_emotion_var.get():
                        if self.last_spoken_emotion != emo:
                            tts.speak_async(f"You look {emo}")
                            self.last_spoken_emotion = emo
                else:
                    self.current_emotion = None
                    self.current_face_box = None

            # -------- STATUS TEXT --------
            if not hand_present:
                status = "STATUS: No Hand"
            else:
                if pred_word != "":
                    status = f"STATUS: Detecting ({pred_word})"
                else:
                    status = "STATUS: Detecting"

            if self.current_emotion:
                status += f" | EMO: {self.current_emotion.upper()}"

            self.status_var.set(status)

            # ========== DRAW OVERLAYS ==========
            vis = latest.copy()
            h, w, _ = vis.shape

            # HOLD TEXT
            if getattr(self, "hold_text", ""):
                cv2.putText(
                    vis,
                    self.hold_text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 200, 0),
                    3
                )

            # FACE + EMOTION BOX
            if self.current_face_box and self.current_emotion:
                x, y, fw, fh = self.current_face_box
                cv2.rectangle(vis, (x,y), (x+fw,y+fh), (50,220,80), 2)
                cv2.putText(vis, self.current_emotion.upper(), (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (50,220,80), 2)

            # HAND BOX + FLOATING TEXT
            if lm is not None:
                xs = [int(p.x * w) for p in lm.landmark]
                ys = [int(p.y * h) for p in lm.landmark]

                x1, x2 = min(xs)-18, max(xs)+18
                y1, y2 = min(ys)-18, max(ys)+18

                # neon dual border
                for i, thick in enumerate([6,3]):
                    col = (0,230,200) if i == 1 else (30,160,120)
                    cv2.rectangle(vis, (x1-i, y1-i), (x2+i, y2+i), col, thick)

                # Floating text
                float_txt = self.stable_word.upper()
                if self.sentence_current:
                    float_txt = " ".join(self.sentence_current)

                if float_txt:
                    cv2.putText(
                        vis, float_txt,
                        (x1, y1 - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (200,255,240),
                        2
                    )

            # -------- Update UI --------
            vis_small = cv2.resize(vis, (CAM_W, CAM_H))
            img = cv2.cvtColor(vis_small, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=im_pil)

            self._imgtk = imgtk
            self.cam_label.configure(image=imgtk)

        except Exception as e:
            print("[UPDATE ERROR]", e)
            traceback.print_exc()

        self.root.after(REFRESH_MS, self.update_frame)
    # ------------------- CLOSE APPLICATION -------------------
    def close(self):
        try:
            self.cam_worker.stop()
        except:
            pass

        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except:
            pass


# ------------------- RUN APP -------------------
def main():
    root = tk.Tk()

    # Window Size
    win_w = CAM_W + 420
    win_h = max(CAM_H + 60, 720)

    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()

    x = max(0, (screen_w - win_w) // 2)
    y = max(0, (screen_h - win_h) // 2)

    root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    app = SignARApp(root)

    def on_close():
        if messagebox.askokcancel("Quit", "Quit SignAR?"):
            app.close()
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    print("[APP] Running SignAR...")
    root.mainloop()


if __name__ == "__main__":
    main()
