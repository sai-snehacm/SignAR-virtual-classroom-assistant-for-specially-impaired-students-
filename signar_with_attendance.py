# signar_with_attendance.py
# SignAR + Face Recognition Attendance (Option 1: Register Face + Mark Attendance)
# - Multiple students
# - Daily CSV attendance: attendance_YYYY-MM-DD.csv
# - Uses face_recognition for encodings
# - Non-blocking registration & recognition (threads)
# - Integrates into the Commit-only SignAR UI

import os
import time
import json
import uuid
import threading
import traceback
from datetime import datetime, date

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

import mediapipe as mp
import pyttsx3
import winsound
import tensorflow as tf
import queue
import pickle

# <-- NEW dependency -->
import face_recognition

# ---------------- CONFIG ----------------
MODEL_FILE = "keypoints_model.h5"
CLASSES_FILE = "keypoints_classes.json"

EMOTION_MODEL_FILE = "emotion_model.h5"
EMOTION_LABELS_FILE = "emotion_labels.txt"

EXPORT_FOLDER = "exports"
FACES_FOLDER = "faces"                # store per-student images (optional)
ENCODINGS_FILE = os.path.join(FACES_FOLDER, "encodings.pkl")  # saved encodings
os.makedirs(EXPORT_FOLDER, exist_ok=True)
os.makedirs(FACES_FOLDER, exist_ok=True)

CAM_W, CAM_H = 800, 520
REFRESH_MS = 33            # ~30 FPS
STABLE_FRAMES = 6         # frames for stability
HOLD_SECONDS = 1          # seconds to hold to confirm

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
hands_detector = mp_hands.Hands(max_num_hands=1,
                                min_detection_confidence=0.6,
                                min_tracking_confidence=0.6)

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

    def _synth_to_wav(self, text, out_path):
        with self.engine_lock:
            try:
                d = os.path.dirname(out_path)
                if d and not os.path.exists(d):
                    os.makedirs(d, exist_ok=True)
                self.engine.save_to_file(text, out_path)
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
                try:
                    winsound.PlaySound(wav, winsound.SND_FILENAME)  # blocking
                except Exception as e:
                    print("[TTS] play error:", e)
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
        except Exception:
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

# ---------------- FACE ENCODINGS UTILITIES ----------------
def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, "rb") as fh:
                data = pickle.load(fh)
                # data: list of dicts { 'name': name, 'encoding': np.array }
                return data
        except Exception as e:
            print("[FACES] load error:", e)
            return []
    return []

def save_encodings(data):
    try:
        with open(ENCODINGS_FILE, "wb") as fh:
            pickle.dump(data, fh)
    except Exception as e:
        print("[FACES] save error:", e)

def add_encoding(name, encoding):
    data = load_encodings()
    # if name already has encodings, append (we allow multiple encs per name)
    found = False
    for entry in data:
        if entry["name"] == name:
            entry["encodings"].append(encoding)
            found = True
            break
    if not found:
        data.append({"name": name, "encodings": [encoding]})
    save_encodings(data)

# ---------------- ATTENDANCE UTILITIES ----------------
def attendance_filename_for_today():
    today = date.today().isoformat()  # YYYY-MM-DD
    return f"attendance_{today}.csv"

def mark_attendance_for_name(name):
    fname = attendance_filename_for_today()
    # ensure file exists and header
    if not os.path.exists(fname):
        with open(fname, "w", encoding="utf-8") as fh:
            fh.write("Name,Date,Time\n")
    # check duplicates
    now = datetime.now()
    timestr = now.strftime("%I:%M %p")
    datestr = now.date().isoformat()
    # read existing to check if name exists
    already = False
    with open(fname, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip() == "":
                continue
            parts = line.strip().split(",")
            if len(parts) >= 1 and parts[0] == name:
                already = True
                break
    if not already:
        with open(fname, "a", encoding="utf-8") as fh:
            fh.write(f"{name},{datestr},{timestr}\n")
    return not already  # True if newly added

# ---------------- MAIN APP ----------------
class SignARApp:
    def __init__(self, root):
        self.root = root
        root.title("SignAR — With Attendance")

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
        self.right_frame = tk.Frame(root, width=420, bg="#0b0b0b")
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
                 fg="#00ffd6", bg="#0b0b0b", wraplength=360, justify="left").pack(anchor="nw", pady=(4,8))

        # commit / speak buttons (commit-only behavior)
        tk.Button(self.right_frame, text="Commit Sentence", bg="#07b3a8", command=self.commit_sentence,
                  width=28, height=2).pack(pady=4)
        tk.Button(self.right_frame, text="🔊 Speak Sentence (Preview)", bg="#7fb8ff",
                  command=self.preview_sentence, width=28, height=2).pack(pady=4)

        # Attendance buttons (NEW)
        tk.Label(self.right_frame, text="Attendance (Face Recognition):", fg="#ffd27f", bg="#0b0b0b").pack(anchor="nw", pady=(12,4))
        tk.Button(self.right_frame, text="Register Face", bg="#ffc36b", command=self.popup_register_face,
                  width=28, height=2).pack(pady=4)
        tk.Button(self.right_frame, text="Mark Attendance (Scan Now)", bg="#ffd08f", command=self.start_mark_attendance,
                  width=28, height=2).pack(pady=4)

        # download summary buttons
        tk.Button(self.right_frame, text="💾 Download Summary (Text)", bg="#ffc880",
                  command=self.download_summary_text, width=28, height=2).pack(pady=6)
        tk.Button(self.right_frame, text="🎧 Download Summary (Audio)", bg="#e8a6ff",
                  command=self.download_summary_audio, width=28, height=2).pack(pady=4)

        # emotion
        tk.Label(self.right_frame, text="Emotion:", fg="#ff82a7", bg="#0b0b0b").pack(anchor="nw", pady=(10,0))
        self.emotion_var = tk.StringVar(value="(none)")
        tk.Label(self.right_frame, textvariable=self.emotion_var, font=("Helvetica",16,"bold"),
                 fg="#ffaaea", bg="#0b0b0b").pack(anchor="nw", pady=(4,8))

        # summary
        tk.Label(self.right_frame, text="Committed Sentences:", fg="#cfeff0", bg="#0b0b0b").pack(anchor="nw")
        self.summary_text = tk.Text(self.right_frame, width=40, height=8, bg="#0b0b0b", fg="#fff", bd=0)
        self.summary_text.insert("1.0", "(none)\n")
        self.summary_text.config(state="disabled")
        self.summary_text.pack(anchor="nw", pady=(4,8))

        # status
        self.status_var = tk.StringVar(value="STATUS: Ready")
        tk.Label(self.right_frame, textvariable=self.status_var, fg="#fff", bg="#0b0b0b").pack(anchor="sw", pady=4)

        # state for signar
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

        # keep reference for image
        self._imgtk = None

        # load encodings into memory once
        self.known_faces = load_encodings()  # list of {'name':..., 'encodings': [np arrays]}

        # start UI loop
        self.root.after(REFRESH_MS, self.update_frame)

    # ---------------- SignAR functions (unchanged behavior) ----------------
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
        # Only speak on commit (queued)
        tts.speak_async(sentence)

    def preview_sentence(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Preview", "No sentence to preview.")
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

    # ---------------- Face Registration ----------------
    def popup_register_face(self):
        # ask for student name
        name = simpledialog.askstring("Register Face", "Enter student name (e.g. Sneha):", parent=self.root)
        if not name:
            return
        # start registration in a thread (non-blocking)
        threading.Thread(target=self.register_face_capture, args=(name.strip(),), daemon=True).start()

    def register_face_capture(self, name, num_samples=5, wait_between=0.6):
        """
        Capture num_samples frames and extract face encodings.
        Save images under faces/{name}/ and encoding in encodings.pkl
        """
        self.status_var.set(f"STATUS: Capturing face for {name} ...")
        collected_encs = []
        saved_dir = os.path.join(FACES_FOLDER, name)
        os.makedirs(saved_dir, exist_ok=True)
        captured = 0
        start_time = time.time()
        # capture until collected num_samples or timeout
        timeout = 15  # seconds
        while captured < num_samples and (time.time() - start_time) < timeout:
            frame = self.cam_worker.get()
            if frame is None:
                time.sleep(0.1)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # detect faces
            face_locs = face_recognition.face_locations(rgb)
            if len(face_locs) == 0:
                # prompt user to center face
                self.status_var.set(f"STATUS: No face detected for {name} — position your face ({captured}/{num_samples})")
                time.sleep(0.4)
                continue
            # take the largest face (primary)
            areas = [( (b-t)*(r-l), i) for i, (t,r,b,l) in enumerate(face_locs)]
            areas.sort(reverse=True)
            best_idx = areas[0][1]
            top, right, bottom, left = face_locs[best_idx]
            face_image = rgb[top:bottom, left:right]
            # compute enc
            encs = face_recognition.face_encodings(rgb, known_face_locations=[face_locs[best_idx]])
            if len(encs) == 0:
                self.status_var.set(f"STATUS: Could not compute encoding ({captured}/{num_samples})")
                time.sleep(0.3)
                continue
            enc = encs[0]
            # save sample image
            img_path = os.path.join(saved_dir, f"{name}_{captured+1}.jpg")
            cv2.imwrite(img_path, cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR))
            collected_encs.append(enc)
            captured += 1
            self.status_var.set(f"STATUS: Captured {captured}/{num_samples} for {name}")
            time.sleep(wait_between)
        if len(collected_encs) == 0:
            messagebox.showerror("Register Face", f"Could not capture face for {name}. Try again.")
            self.status_var.set("STATUS: Ready")
            return
        # add to encodings file
        for e in collected_encs:
            add_encoding(name, e)
        # reload known faces
        self.known_faces = load_encodings()
        messagebox.showinfo("Register Face", f"Registered {name} ({len(collected_encs)} samples).")
        self.status_var.set("STATUS: Ready")

    # ---------------- Mark Attendance ----------------
    def start_mark_attendance(self):
        # run recognition in background thread so UI doesn't freeze
        threading.Thread(target=self.mark_attendance_now, daemon=True).start()

    def mark_attendance_now(self, top_k=1, tolerance=0.5):
        """Capture a frame, find face(s), compare with known encodings, and mark attendance for matches."""
        self.status_var.set("STATUS: Scanning for faces...")
        frame = self.cam_worker.get()
        if frame is None:
            time.sleep(0.1)
            frame = self.cam_worker.get()
            if frame is None:
                messagebox.showerror("Attendance", "No camera frame available.")
                self.status_var.set("STATUS: Ready")
                return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locs = face_recognition.face_locations(rgb)
        if len(face_locs) == 0:
            messagebox.showinfo("Attendance", "No face detected. Ask student to face the camera.")
            self.status_var.set("STATUS: Ready")
            return
        face_encs = face_recognition.face_encodings(rgb, face_locs)
        if len(face_encs) == 0:
            messagebox.showinfo("Attendance", "Could not compute face encodings.")
            self.status_var.set("STATUS: Ready")
            return

        known = load_encodings()  # fresh load
        names_marked = []
        for enc in face_encs:
            # compare with all known encodings
            best_name = None
            best_dist = 1.0
            for entry in known:
                for kenc in entry.get("encodings", []):
                    dist = face_recognition.face_distance([kenc], enc)[0]
                    if dist < best_dist:
                        best_dist = dist
                        best_name = entry["name"]
            if best_name is not None and best_dist <= tolerance:
                # mark attendance
                newly_added = mark_attendance_for_name(best_name)
                names_marked.append((best_name, newly_added, best_dist))
            else:
                names_marked.append((None, False, best_dist))

        # Build result message
        msgs = []
        for nm, added, dist in names_marked:
            if nm is None:
                msgs.append(f"Unknown face (dist={dist:.2f})")
            else:
                if added:
                    msgs.append(f"Attendance marked: {nm} (dist={dist:.2f})")
                else:
                    msgs.append(f"Already marked today: {nm} (dist={dist:.2f})")

        messagebox.showinfo("Attendance", "\n".join(msgs))
        # also show last marking in status
        self.status_var.set("STATUS: Ready")

    # ---------------- Main Loop ----------------
    def update_frame(self):
        try:
            frame = self.cam_worker.get()
            if frame is None:
                self.root.after(REFRESH_MS, self.update_frame)
                return

            vis = frame.copy()
            h, w, _ = vis.shape

            # sign detection (same as earlier)
            keypoints, lm = extract_keypoints(vis)
            pred_word = ""

            if keypoints is not None:
                try:
                    pred = model.predict(keypoints.reshape(1, -1), verbose=0)[0]
                    pred_word = classes[int(np.argmax(pred))]
                except Exception:
                    pred_word = ""

                # stability counting
                if pred_word == self.stable_word:
                    self.stable_count += 1
                else:
                    self.stable_word = pred_word
                    self.stable_count = 1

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
                        self.stable_word = ""
                        self.stable_count = 0
                        self.hold_target = None
                        self.hold_started = None
                else:
                    pass
            else:
                pred_word = ""
                self.stable_word = ""
                self.stable_count = 0
                self.hold_target = None
                self.hold_started = None

            # update UI current word
            self.current_word_var.set(pred_word.upper() if pred_word else "(none)")

            # emotion (throttled)
            self.frame_counter += 1
            if self.frame_counter % EMOTION_FREQUENCY == 0:
                emo = detect_emotion(vis)
                self.emotion_var.set(emo if emo else "(none)")

            # overlay current word above hand
            if lm is not None:
                try:
                    xs = [int(p.x * w) for p in lm.landmark]
                    ys = [int(p.y * h) for p in lm.landmark]
                    x1, x2 = min(xs)-20, max(xs)+20
                    y1, y2 = min(ys)-20, max(ys)+20
                    for i, th in enumerate([6,4,2]):
                        color = (0,230,200) if i == 2 else (30,160,120)
                        cv2.rectangle(vis, (x1-i, y1-i), (x2+i, y2+i), color, th)
                    if pred_word:
                        display = pred_word.upper()
                        tx, ty = x1, max(30, y1-25)
                        cv2.putText(vis, display, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 6, cv2.LINE_AA)
                        cv2.putText(vis, display, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,255,240), 2, cv2.LINE_AA)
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

# ---------------- RUN ----------------
def main():
    root = tk.Tk()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w = CAM_W + 420
    win_h = 760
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
