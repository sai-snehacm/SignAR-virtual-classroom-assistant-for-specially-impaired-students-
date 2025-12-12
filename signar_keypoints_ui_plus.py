# signar_final_attendance.py
# Final SignAR + Attendance single-file application
# Buttons sized: width=22, height=1 (Option B)
# Requirements:
# pip install mediapipe opencv-python pillow pyttsx3 tensorflow face_recognition

import os
import time
import json
import uuid
import threading
import traceback
from datetime import datetime, date
import csv

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import mediapipe as mp
import pyttsx3
import winsound
import tensorflow as tf
import queue

import face_recognition

# ---------------- CONFIG ----------------
MODEL_FILE = "keypoints_model.h5"
CLASSES_FILE = "keypoints_classes.json"

EMOTION_MODEL_FILE = "emotion_model.h5"
EMOTION_LABELS_FILE = "emotion_labels.txt"

EXPORT_FOLDER = "exports"
FACE_DB = "face_db"
ATTENDANCE_CSV = "attendance_log.csv"

os.makedirs(EXPORT_FOLDER, exist_ok=True)
os.makedirs(FACE_DB, exist_ok=True)

CAM_W, CAM_H = 800, 520
REFRESH_MS = 33
STABLE_FRAMES = 6
HOLD_SECONDS = 1

EMOTION_IMG_SIZE = 48
EMOTION_FREQUENCY = 10

# ---------------- LOAD SIGN MODEL ----------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(CLASSES_FILE):
    raise FileNotFoundError("Place keypoints_model.h5 and keypoints_classes.json next to this file.")

print("[INFO] Loading sign model...")
model = tf.keras.models.load_model(MODEL_FILE)
with open(CLASSES_FILE, "r", encoding="utf-8") as fh:
    classes = json.load(fh)
print(f"[INFO] Loaded {len(classes)} classes")

# ---------------- LOAD EMOTION MODEL (optional) ----------------
emotion_model = None
emotion_labels = {}
if os.path.exists(EMOTION_MODEL_FILE) and os.path.exists(EMOTION_LABELS_FILE):
    try:
        print("[INFO] Loading emotion model...")
        emotion_model = tf.keras.models.load_model(EMOTION_MODEL_FILE)
        with open(EMOTION_LABELS_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                if ":" in line:
                    idx, lbl = line.strip().split(":", 1)
                    emotion_labels[int(idx)] = lbl
        print("[INFO] Emotion labels:", emotion_labels)
    except Exception as e:
        print("[WARN] Could not load emotion model:", e)
else:
    print("[WARN] Emotion model/labels not found — continuing without emotion.")

# ---------------- MEDIAPIPE HANDS ----------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- STABLE TTS WORKER ----------------
class SimpleTTS:
    def __init__(self, rate=170):
        self.engine = pyttsx3.init()
        try:
            self.engine.setProperty("rate", rate)
        except Exception:
            pass
        self.engine_lock = threading.Lock()
        self.q = queue.Queue()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _synth_to_wav(self, text, path):
        with self.engine_lock:
            try:
                d = os.path.dirname(path)
                if d and not os.path.exists(d):
                    os.makedirs(d, exist_ok=True)
                self.engine.save_to_file(text, path)
                self.engine.runAndWait()
                return True
            except Exception as e:
                print("[TTS] synth error:", e)
                return False

    def _loop(self):
        while True:
            text = self.q.get()
            try:
                if not text or not str(text).strip():
                    self.q.task_done()
                    continue
                wav = os.path.join(EXPORT_FOLDER, f"tts_{uuid.uuid4().hex}.wav")
                ok = self._synth_to_wav(text, wav)
                if not ok:
                    print("[TTS] synth failed for:", text)
                    self.q.task_done()
                    continue
                # blocking playback so queue items play in order
                try:
                    winsound.PlaySound(wav, winsound.SND_FILENAME)
                except Exception as e:
                    print("[TTS] play error:", e)
                # cleanup
                try:
                    if os.path.exists(wav):
                        os.remove(wav)
                except:
                    pass
            except Exception as e:
                print("[TTS] worker exception:", e)
            finally:
                try:
                    self.q.task_done()
                except:
                    pass

    def speak_async(self, text):
        try:
            self.q.put(str(text))
        except Exception as e:
            print("[TTS] queue put error:", e)

    def save_wav(self, text, out_path):
        def _save():
            base, ext = os.path.splitext(out_path)
            if ext.lower() != ".wav":
                out = base + ".wav"
            else:
                out = out_path
            ok = self._synth_to_wav(text, out)
            if ok:
                print("[TTS] Saved WAV:", out)
        threading.Thread(target=_save, daemon=True).start()
        return True, None, out_path

tts = SimpleTTS()

# ---------------- KEYPOINT EXTRACTION ----------------
def extract_keypoints(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands_detector.process(rgb)
    if not res or not getattr(res, "multi_hand_landmarks", None):
        return None, None
    lm = res.multi_hand_landmarks[0]
    arr = []
    for p in lm.landmark:
        arr.extend([p.x, p.y, p.z])
    return np.array(arr, dtype=np.float32), lm

# ---------------- EMOTION DETECTION ----------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_emotion(frame_bgr):
    if emotion_model is None:
        return None
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 4)
        if len(faces) == 0:
            return None
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (EMOTION_IMG_SIZE, EMOTION_IMG_SIZE))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=(0, -1))
        pred = emotion_model.predict(face, verbose=0)[0]
        return emotion_labels.get(int(np.argmax(pred)), None)
    except Exception as e:
        print("[EMO] error:", e)
        return None

# ---------------- CAMERA WORKER ----------------
class CameraWorker(threading.Thread):
    def __init__(self, index=0):
        super().__init__(daemon=True)
        try:
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        except:
            self.cap = cv2.VideoCapture(index)
        self.lock = threading.Lock()
        self.running = True
        self.latest = None

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            with self.lock:
                self.latest = frame
            time.sleep(0.01)

    def get(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def stop(self):
        self.running = False
        try:
            self.cap.release()
        except:
            pass

# ---------------- FACE / ATTENDANCE UTILITIES ----------------
def register_new_student(frame, name, capture_count=5):
    """
    Capture multiple frames around provided frame to compute a stable encoding.
    Save encoding as .npy in face_db.
    Returns True on success.
    This function is designed to be called in a background thread.
    """
    try:
        # take small buffer of frames (we already have one)
        encs = []
        # try to collect `capture_count` encodings
        for i in range(capture_count):
            # get current camera frame from the global camera if possible
            # if this frame is static, we still compute from it; in UI we call with current frame repeatedly
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # detect face locations and encodings
            boxes = face_recognition.face_locations(rgb, model="hog")
            if not boxes:
                # try a tiny wait and re-capture (if camera active)
                time.sleep(0.15)
                continue
            encs_local = face_recognition.face_encodings(rgb, boxes)
            if not encs_local:
                time.sleep(0.15)
                continue
            encs.append(encs_local[0])
            time.sleep(0.12)

        if len(encs) == 0:
            return False

        # average encodings to make more stable
        final_enc = np.mean(np.stack(encs, axis=0), axis=0)

        # save
        out_file = os.path.join(FACE_DB, f"{name}.npy")
        np.save(out_file, final_enc)
        return True
    except Exception as e:
        print("[REG] error:", e)
        return False

def recognize_face(frame, threshold=0.6):
    """
    Recognize a single face in the frame, return name or None.
    """
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if not boxes:
            return None
        encs = face_recognition.face_encodings(rgb, boxes)
        if not encs:
            return None
        enc = encs[0]

        best_name = None
        best_dist = threshold

        for fn in os.listdir(FACE_DB):
            if not fn.lower().endswith(".npy"):
                continue
            name = fn[:-4]
            saved = np.load(os.path.join(FACE_DB, fn))
            dist = np.linalg.norm(saved - enc)
            if dist < best_dist:
                best_dist = dist
                best_name = name

        return best_name
    except Exception as e:
        # don't spam UI with dlib/face errors
        # print("[RECOG] error:", e)
        return None

def mark_attendance(name):
    """
    Mark attendance for `name` in ATTENDANCE_CSV.
    Writes only once per day per student.
    """
    try:
        if name is None:
            return False
        today = date.today().strftime("%Y-%m-%d")
        # read existing
        existing = set()
        if os.path.exists(ATTENDANCE_CSV):
            with open(ATTENDANCE_CSV, "r", newline="", encoding="utf-8") as f:
                r = csv.reader(f)
                for row in r:
                    if len(row) >= 4:
                        existing.add((row[0], row[2]))  # (name, date)

        if (name, today) in existing:
            return False

        ts = datetime.now().strftime("%H:%M:%S")
        with open(ATTENDANCE_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([name, "Present", today, ts])
        return True
    except Exception as e:
        print("[ATT] error:", e)
        return False

# ---------------- MAIN APPLICATION UI ----------------
class SignARApp:
    def __init__(self, root):
        self.root = root
        root.title("SignAR — Commit-only + Attendance")

        # lock for state updates
        self.lock = threading.Lock()

        # left camera
        self.left_frame = tk.Frame(root, bg="#101010")
        self.left_frame.pack(side="left", padx=12, pady=12)
        self.cam_border = tk.Frame(self.left_frame, bg="#202020", bd=6)
        self.cam_border.pack()
        self.cam_label = tk.Label(self.cam_border, bg="black")
        self.cam_label.pack()

        # right panel
        self.right_frame = tk.Frame(root, width=360, bg="#0b0b0b")
        self.right_frame.pack(side="right", fill="y", padx=12, pady=12)

        tk.Label(self.right_frame, text="SignAR — Sentence Builder", font=("Helvetica",18,"bold"),
                 fg="#fff", bg="#0b0b0b").pack(anchor="nw", pady=(6,10))

        # current word
        tk.Label(self.right_frame, text="Current Word:", fg="#ffd27f", bg="#0b0b0b").pack(anchor="nw")
        self.current_word_var = tk.StringVar(value="(none)")
        tk.Label(self.right_frame, textvariable=self.current_word_var, font=("Helvetica",20,"bold"),
                 fg="#00ffaa", bg="#0b0b0b").pack(anchor="nw", pady=(4,8))

        # current sentence
        tk.Label(self.right_frame, text="Current Sentence:", fg="#9fffdc", bg="#0b0b0b").pack(anchor="nw")
        self.cur_sentence_var = tk.StringVar(value="(empty)")
        tk.Label(self.right_frame, textvariable=self.cur_sentence_var, font=("Helvetica",14),
                 fg="#00ffd6", bg="#0b0b0b", wraplength=320, justify="left").pack(anchor="nw", pady=(4,8))

        # buttons (size Option B: width=22, height=1)
        btn_w, btn_h = 22, 1

        tk.Button(self.right_frame, text="Commit Sentence", bg="#07b3a8", command=self.commit_sentence,
                  width=btn_w, height=btn_h).pack(pady=4)

        tk.Button(self.right_frame, text="🔊 Preview Speak", bg="#7fb8ff", command=self.preview_sentence,
                  width=btn_w, height=btn_h).pack(pady=4)

        tk.Button(self.right_frame, text="💾 Download Summary (Text)", bg="#ffc880",
                  command=self.download_summary_text, width=btn_w, height=btn_h).pack(pady=4)

        tk.Button(self.right_frame, text="🎧 Download Summary (Audio)", bg="#e8a6ff",
                  command=self.download_summary_audio, width=btn_w, height=btn_h).pack(pady=4)

        # emotion
        tk.Label(self.right_frame, text="Emotion:", fg="#ff82a7", bg="#0b0b0b").pack(anchor="nw", pady=(10,0))
        self.emotion_var = tk.StringVar(value="(none)")
        tk.Label(self.right_frame, textvariable=self.emotion_var, font=("Helvetica",16,"bold"),
                 fg="#ffaaea", bg="#0b0b0b").pack(anchor="nw", pady=(4,8))

        # attendance
        tk.Label(self.right_frame, text="Attendance System", fg="#81ffda", bg="#0b0b0b",
                 font=("Helvetica",13,"bold")).pack(anchor="nw", pady=(8,4))

        tk.Button(self.right_frame, text="Register New Student", bg="#9dff8c",
                  command=self.prompt_register_student, width=btn_w, height=btn_h).pack(pady=4)

        self.attendance_enabled = False
        self.attendance_btn = tk.Button(self.right_frame, text="Enable Attendance", bg="#ffed8c",
                                        command=self.toggle_attendance, width=btn_w, height=btn_h)
        self.attendance_btn.pack(pady=4)

        # summary
        tk.Label(self.right_frame, text="Committed Sentences:", fg="#cfeff0", bg="#0b0b0b").pack(anchor="nw")
        self.summary_text = tk.Text(self.right_frame, width=40, height=8, bg="#0b0b0b", fg="#fff", bd=0)
        self.summary_text.insert("1.0", "(none)\n")
        self.summary_text.config(state="disabled")
        self.summary_text.pack(anchor="nw", pady=(4,8))

        # status
        self.status_var = tk.StringVar(value="STATUS: Ready")
        tk.Label(self.right_frame, textvariable=self.status_var, fg="#fff", bg="#0b0b0b").pack(anchor="sw", pady=4)

        # state
        self.sentence_current = []
        self.stable_word = ""
        self.stable_count = 0
        self.hold_target = None
        self.hold_started = None

        self.frame_counter = 0
        self.last_added_time = 0

        # camera worker
        self.cam_worker = CameraWorker(0)
        self.cam_worker.start()

        self._imgtk = None
        self.root.after(REFRESH_MS, self.update_frame)

    # ---------------- BUTTONS / UI ----------------
    def commit_sentence(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Commit", "No words to commit.")
                return
            sentence = " ".join(self.sentence_current)
            # add to summary
            self.summary_text.config(state="normal")
            cur = self.summary_text.get("1.0", "end").strip()
            if cur == "(none)":
                self.summary_text.delete("1.0", "end")
            self.summary_text.insert("end", sentence + "\n")
            self.summary_text.config(state="disabled")
            # clear current
            self.sentence_current = []
            self.cur_sentence_var.set("(empty)")
        # Speak committed sentence (queued)
        tts.speak_async(sentence)

    def preview_sentence(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Preview", "No sentence to speak.")
                return
            text = " ".join(self.sentence_current)
        tts.speak_async(text)

    def download_summary_text(self):
        content = self.summary_text.get("1.0", "end").strip()
        if content == "(none)" or not content:
            messagebox.showinfo("Download", "No summary to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text","*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        messagebox.showinfo("Saved", f"Saved summary to:\n{path}")

    def download_summary_audio(self):
        content = self.summary_text.get("1.0", "end").strip()
        if content == "(none)" or not content:
            messagebox.showinfo("Audio", "No summary to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV","*.wav")])
        if not path:
            return
        tts.save_wav(content, path)
        messagebox.showinfo("Saved", f"Saved audio to:\n{path}")

    # ---------- Attendance helpers ----------
    def prompt_register_student(self):
        # get name then run registration in background thread
        name = simpledialog.askstring("Register Student", "Enter student's name (no spaces recommended):")
        if not name:
            return
        # capture a single current frame to pass to registration
        frame = self.cam_worker.get()
        if frame is None:
            messagebox.showerror("Error", "Camera not ready.")
            return

        def _run_register():
            self.status_var.set("STATUS: Registering student...")
            ok = register_new_student(frame, name)
            if ok:
                messagebox.showinfo("Success", f"Student '{name}' registered.")
            else:
                messagebox.showerror("Failed", "Could not register student (face not detected).")
            self.status_var.set("STATUS: Ready")

        threading.Thread(target=_run_register, daemon=True).start()

    def toggle_attendance(self):
        self.attendance_enabled = not self.attendance_enabled
        if self.attendance_enabled:
            self.attendance_btn.config(text="Disable Attendance", bg="#ff8c8c")
            messagebox.showinfo("Attendance", "Attendance Enabled")
        else:
            self.attendance_btn.config(text="Enable Attendance", bg="#ffed8c")
            messagebox.showinfo("Attendance", "Attendance Disabled")

    # ---------------- MAIN LOOP ----------------
    def update_frame(self):
        try:
            frame = self.cam_worker.get()
            if frame is None:
                self.root.after(REFRESH_MS, self.update_frame)
                return

            vis = frame.copy()
            h, w, _ = vis.shape

            # -------- SIGN DETECTION --------
            keypoints, lm = extract_keypoints(vis)
            pred_word = ""

            if keypoints is not None:
                try:
                    pred = model.predict(keypoints.reshape(1, -1), verbose=0)[0]
                    pred_word = classes[int(np.argmax(pred))]
                except Exception:
                    pred_word = ""

                # stability
                if pred_word == self.stable_word:
                    self.stable_count += 1
                else:
                    self.stable_word = pred_word
                    self.stable_count = 1

                # hold confirm
                if self.stable_count >= STABLE_FRAMES and pred_word:
                    if self.hold_target != pred_word:
                        self.hold_target = pred_word
                        self.hold_started = time.time()

                    elapsed = time.time() - (self.hold_started or time.time())
                    if elapsed >= HOLD_SECONDS:
                        with self.lock:
                            if not self.sentence_current or self.sentence_current[-1] != pred_word:
                                self.sentence_current.append(pred_word)
                                self.cur_sentence_var.set(" ".join(self.sentence_current))
                                self.last_added_time = time.time()
                        # reset
                        self.stable_word = ""
                        self.stable_count = 0
                        self.hold_target = None
                        self.hold_started = None
            else:
                pred_word = ""
                self.stable_word = ""
                self.stable_count = 0
                self.hold_target = None
                self.hold_started = None

            # show current predicted word
            self.current_word_var.set(pred_word.upper() if pred_word else "(none)")

            # -------- EMOTION (throttled) --------
            self.frame_counter += 1
            if self.frame_counter % EMOTION_FREQUENCY == 0:
                emo = detect_emotion(vis)
                self.emotion_var.set(emo if emo else "(none)")

            # -------- ATTENDANCE (if enabled) --------
            if self.attendance_enabled:
                name = recognize_face(frame)
                if name:
                    ok = mark_attendance(name)
                    if ok:
                        self.status_var.set(f"Attendance marked: {name}")
                    else:
                        self.status_var.set(f"Attendance already marked: {name}")

            # -------- DRAW BBOX & WORD --------
            if lm is not None:
                try:
                    xs = [int(p.x * w) for p in lm.landmark]
                    ys = [int(p.y * h) for p in lm.landmark]
                    x1, x2 = min(xs)-20, max(xs)+20
                    y1, y2 = min(ys)-20, max(ys)+20
                    for i, th in enumerate([6,4,2]):
                        color = (0,230,200) if i==2 else (30,160,120)
                        cv2.rectangle(vis, (x1-i, y1-i), (x2+i, y2+i), color, th)
                    if pred_word:
                        txt = pred_word.upper()
                        tx, ty = x1, max(30, y1-25)
                        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 6, cv2.LINE_AA)
                        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,255,240), 2, cv2.LINE_AA)
                except Exception:
                    pass

            # update Tk image
            final = cv2.resize(vis, (CAM_W, CAM_H))
            final = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(Image.fromarray(final))
            self._imgtk = imgtk
            self.cam_label.configure(image=imgtk)

        except Exception as e:
            print("[UPDATE ERROR]", e)
            traceback.print_exc()

        self.root.after(REFRESH_MS, self.update_frame)

    def close(self):
        try:
            self.cam_worker.stop()
        except:
            pass
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except:
            pass

# ---------------- RUN APP ----------------
def main():
    root = tk.Tk()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w = CAM_W + 420
    win_h = 720
    x = max(0, (screen_w - win_w) // 2)
    y = max(0, (screen_h - win_h) // 2)
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    app = SignARApp(root)

    def on_close():
        if messagebox.askokcancel("Quit", "Exit SignAR?"):
            app.close()
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()

if __name__ == "__main__":
    main()
