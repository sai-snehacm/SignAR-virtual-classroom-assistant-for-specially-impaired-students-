# signar_split_with_emotion.py
# Merged SignAR with Emotion overlay
# Based on user's signar_split_simple_audio.py with added face box + emotion label
#
# Requirements (same as before):
# pip install mediapipe opencv-python pillow pyttsx3 tensorflow
# This script expects:
# - keypoints_model.h5
# - keypoints_classes.json
# - (optional) C:/Users/Sneha/OneDrive/Desktop/Project/emotion_dataset/emotion_model.h5
# - (optional) C:/Users/Sneha/OneDrive/Desktop/Project/emotion_dataset/emotion_labels.json
#
# Notes:
# - Emotion detection runs at reduced frequency to save CPU.
# - Face detection uses OpenCV Haarcascade (bundled with OpenCV).
# - If emotion model absent, emotion overlay is simply disabled.

import os
import time
import json
import uuid
import threading
import traceback
from datetime import datetime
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
EXPORT_FOLDER = "exports"
os.makedirs(EXPORT_FOLDER, exist_ok=True)

# Emotion model location provided by user
EMOTION_BASE = r"C:/Users/Sneha/OneDrive/Desktop/Project/emotion_dataset"
EMOTION_MODEL_FILE = os.path.join(EMOTION_BASE, "emotion_model.h5")
EMOTION_LABELS_FILE = os.path.join(EMOTION_BASE, "emotion_labels.json")

# UI sizes
CAM_W, CAM_H = 800, 520   # left camera rendering size
REFRESH_MS = 33          # ~30 FPS

# Stability/hold config
STABLE_FRAMES = 20       # frames of same predicted word to consider "detected"
HOLD_SECONDS = 3         # 3 second hold to confirm the word

# ----------------- Load models -----------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(CLASSES_FILE):
    raise FileNotFoundError("Place keypoints_model.h5 and keypoints_classes.json next to this file.")

print("[INFO] Loading keypoints model...")
model = tf.keras.models.load_model(MODEL_FILE)
with open(CLASSES_FILE, "r", encoding="utf-8") as fh:
    classes = json.load(fh)
print(f"[INFO] Classes loaded (n={len(classes)})")

# ----------------- Emotion model (optional) -----------------
emotion_model = None
emotion_labels = []
emotion_enabled = False
try:
    if os.path.exists(EMOTION_MODEL_FILE) and os.path.exists(EMOTION_LABELS_FILE):
        print("[INFO] Loading emotion model...")
        emotion_model = tf.keras.models.load_model(EMOTION_MODEL_FILE)
        with open(EMOTION_LABELS_FILE, "r", encoding="utf-8") as fh:
            emotion_labels = json.load(fh)
        # Ensure labels is list
        if isinstance(emotion_labels, dict):
            emotion_labels = [emotion_labels[str(i)] for i in range(len(emotion_labels))]
        emotion_enabled = True
        print("[INFO] Emotion model loaded. Labels:", emotion_labels)
    else:
        print("[INFO] Emotion model not found at:", EMOTION_MODEL_FILE)
except Exception as e:
    print("[WARN] Could not load emotion model:", e)
    emotion_model = None
    emotion_labels = []
    emotion_enabled = False

# Map some emo labels to emoji (optional)
EMOJI_MAP = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "surprise": "😮",
    "fear": "😨",
    "disgust": "🤢",
    "joy": "😊",
    "sadness": "😢",
    "happiness": "😊"
}

def label_to_emoji(label):
    if not label: return ""
    return EMOJI_MAP.get(label.lower(), "")

# ----------------- Mediapipe hands -----------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(max_num_hands=1,
                                min_detection_confidence=0.6,
                                min_tracking_confidence=0.6)

# ----------------- OpenCV face detector (Haarcascade) -----------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ----------------- TTS (pyttsx3 -> WAV -> winsound) -----------------
class SimpleTTS:
    def __init__(self, voice_index=0, rate=160):
        try:
            self.engine = pyttsx3.init()
        except Exception:
            self.engine = None
        if self.engine:
            try:
                voices = self.engine.getProperty("voices")
                if voices and len(voices) > voice_index:
                    self.engine.setProperty("voice", voices[voice_index].id)
            except Exception:
                pass
            try:
                self.engine.setProperty("rate", rate)
            except Exception:
                pass
        self.lock = threading.Lock()

    def _synth_to_wav(self, text, path):
        """Synthesize text to wav synchronously (pyttsx3 save_to_file + runAndWait)."""
        with self.lock:
            try:
                tmp = path
                if not self.engine:
                    return False, "pyttsx3 unavailable"
                self.engine.save_to_file(text, tmp)
                self.engine.runAndWait()  # blocks until finished saving
                return True, None
            except Exception as e:
                return False, str(e)

    def play_wav_async(self, wav_path):
        """Play wav asynchronously (returns immediately). Windows-only (winsound)."""
        try:
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return True
        except Exception as e:
            print("[TTS] play async failed:", e)
            return False

    def play_wav_blocking(self, wav_path):
        """Play wav blocking (waits until playback finishes)."""
        try:
            winsound.PlaySound(wav_path, winsound.SND_FILENAME)
            return True
        except Exception as e:
            print("[TTS] play blocking failed:", e)
            return False

    def speak_async(self, text):
        """Synthesize and play asynchronously."""
        if not self.engine:
            print("[TTS] engine not available")
            return False
        tmp = os.path.join(EXPORT_FOLDER, f"tts_{uuid.uuid4().hex}.wav")
        ok, err = self._synth_to_wav(text, tmp)
        if not ok:
            print("[TTS] synth error:", err)
            return False
        played = self.play_wav_async(tmp)
        # schedule file cleanup in a background thread (delay to ensure playback started)
        def cleanup(path):
            time.sleep(6)
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        threading.Thread(target=cleanup, args=(tmp,), daemon=True).start()
        return played

    def speak_blocking(self, text):
        if not self.engine:
            print("[TTS] engine not available")
            return False
        tmp = os.path.join(EXPORT_FOLDER, f"tts_{uuid.uuid4().hex}.wav")
        ok, err = self._synth_to_wav(text, tmp)
        if not ok:
            print("[TTS] synth error:", err)
            return False
        played = self.play_wav_blocking(tmp)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return played

    def save_wav(self, text, out_path):
        # guarantee .wav
        base, ext = os.path.splitext(out_path)
        if ext.lower() != ".wav":
            out_path = base + ".wav"
        ok, err = self._synth_to_wav(text, out_path)
        return ok, err, out_path

tts = SimpleTTS()

# ----------------- Helper: keypoints extraction -----------------
def extract_keypoints(frame_bgr):
    # re-use hands_detector
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands_detector.process(rgb)
    if not res or not getattr(res, "multi_hand_landmarks", None):
        return None, None
    lm = res.multi_hand_landmarks[0]
    arr = []
    for p in lm.landmark:
        arr.extend([p.x, p.y, p.z])
    return np.array(arr, dtype=np.float32), lm

# ----------------- Camera capture thread (non-blocking) -----------------
class CameraWorker(threading.Thread):
    def __init__(self, device_index=0):
        super().__init__(daemon=True)
        try:
            self.cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        except Exception:
            self.cap = cv2.VideoCapture(device_index)
        self.running = True
        self.lock = threading.Lock()
        self.latest_frame = None
        print("[CAM] opened:", device_index)

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            with self.lock:
                self.latest_frame = frame
            time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def stop(self):
        self.running = False
        try:
            self.cap.release()
        except Exception:
            pass

# ----------------- Tkinter UI -----------------
class SignARApp:
    def __init__(self, root):
        self.root = root
        root.title("SignAR — Simple Audio UI (Split Screen) + Emotion")
        # top-level frames
        self.left_frame = tk.Frame(root, bg="#101010")
        self.left_frame.pack(side="left", padx=12, pady=12)
        self.right_frame = tk.Frame(root, width=360, bg="#0b0b0b")
        self.right_frame.pack(side="right", fill="y", padx=12, pady=12)

        # camera display (Label)
        self.cam_border = tk.Frame(self.left_frame, bg="#202020", bd=6)
        self.cam_border.pack()
        self.cam_label = tk.Label(self.cam_border, bg="black")
        self.cam_label.pack()

        # overlay text variables
        self.hold_text_var = tk.StringVar(value="")
        # overlay show on cam: we'll draw directly on frame before converting to ImageTk

        # Right side UI: sentence builder
        title = tk.Label(self.right_frame, text="SignAR — Sentence Builder", font=("Helvetica", 18, "bold"),
                         fg="#ffffff", bg="#0b0b0b")
        title.pack(anchor="nw", pady=(6,12))

        lbl_cur = tk.Label(self.right_frame, text="Current sentence:", fg="#9fffdc", bg="#0b0b0b")
        lbl_cur.pack(anchor="nw")
        self.cur_sentence_var = tk.StringVar(value="(empty)")
        self.lbl_current = tk.Label(self.right_frame, textvariable=self.cur_sentence_var, font=("Helvetica", 16),
                                    fg="#00ffd6", bg="#0b0b0b", wraplength=320, justify="left")
        self.lbl_current.pack(anchor="nw", pady=(4,12))

        # Buttons
        self.btn_commit = tk.Button(self.right_frame, text="Next Sentence (Commit)", command=self.commit_sentence,
                                    bg="#07b3a8", fg="#001", width=28, height=2)
        self.btn_commit.pack(pady=(4,8))

        self.btn_speak_current = tk.Button(self.right_frame, text="🔊 Speak Current", command=self.speak_current,
                                           bg="#dbeaf3", width=28, height=2)
        self.btn_speak_current.pack(pady=(4,8))

        self.btn_speak_final = tk.Button(self.right_frame, text="🔊 Speak Final", command=self.speak_final,
                                         bg="#7fb8ff", width=28, height=2)
        self.btn_speak_final.pack(pady=(4,8))

        self.btn_save_wav = tk.Button(self.right_frame, text="💾 Save WAV", command=self.save_wav_dialog,
                                      bg="#ffd25b", width=28, height=2)
        self.btn_save_wav.pack(pady=(4,12))

        # summary
        lbl_sum = tk.Label(self.right_frame, text="Session Summary (Committed):", fg="#cfeff0", bg="#0b0b0b")
        lbl_sum.pack(anchor="nw", pady=(8,4))
        self.summary_text = tk.Text(self.right_frame, height=12, width=40, bg="#0b0b0b", fg="#fff", bd=0)
        self.summary_text.pack(anchor="nw", pady=(2,6))
        self.summary_text.insert("1.0", "(none)\n")
        self.summary_text.config(state="disabled")

        # status line
        self.status_var = tk.StringVar(value="STATUS: Ready")
        self.status_label = tk.Label(self.right_frame, textvariable=self.status_var, fg="#ffffff", bg="#0b0b0b")
        self.status_label.pack(anchor="sw", pady=(12,2))

        # internal state
        self.sentence_current = []
        self.committed_sentences = []
        self.session_events = []
        self.lock = threading.Lock()

        # prediction state
        self.stable_word = ""
        self.stable_count = 0
        self.last_word_added_time = 0.0
        self.last_hand_seen_time = time.time()
        self.speak_on_pause_seconds = 3.0

        # hold-to-confirm state
        self.hold_target_word = None
        self.hold_started = None

        # camera worker
        self.cam_worker = CameraWorker(0)
        self.cam_worker.start()

        # emotion state
        self.emotion_enabled = emotion_enabled
        self.emotion_model = emotion_model
        self.emotion_labels = emotion_labels
        self.last_emotion = ""
        self.emotion_conf = 0.0
        self.frame_counter = 0
        # reduce emotion inference frequency to save CPU
        self.EMO_INFER_EVERY = 5  # infer emotion every 5 frames

        # start UI updater
        self._imgtk = None
        self.root.after(REFRESH_MS, self.update_frame)

    # ------------------ UI actions ------------------
    def commit_sentence(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Commit", "No words in current sentence.")
                return
            s = " ".join(self.sentence_current)
            self.committed_sentences.append(s)
            self.session_events.append((time.time(), f"COMMIT:{s}"))
            # clear current
            self.sentence_current = []
            self.cur_sentence_var.set("(empty)")
            # update summary text
            self._update_summary()
            tts.speak_async("Line committed")

    def speak_current(self):
        with self.lock:
            if not self.sentence_current:
                messagebox.showinfo("Speak", "No sentence to speak.")
                return
            text = " ".join(self.sentence_current)
        # speak non-blocking
        tts.speak_async(text)

    def speak_final(self):
        # speak all committed + current in a blocking manner (to ensure order)
        with self.lock:
            lines = self.committed_sentences.copy()
            if self.sentence_current:
                lines.append(" ".join(self.sentence_current))
        if not lines:
            messagebox.showinfo("Speak", "Nothing to speak.")
            return
        final = " . ".join(lines)
        # blocking speak so audio plays in one go in background thread
        threading.Thread(target=lambda: tts.speak_blocking(final), daemon=True).start()

    def save_wav_dialog(self):
        with self.lock:
            lines = self.committed_sentences.copy()
            if self.sentence_current:
                lines.append(" ".join(self.sentence_current))
        if not lines:
            messagebox.showinfo("Save", "No sentences to save.")
            return
        text = " . ".join(lines)
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV","*.wav")])
        if not path:
            return
        ok, err, out = tts.save_wav(text, path)
        if ok:
            messagebox.showinfo("Saved", f"Saved WAV to {out}")
        else:
            messagebox.showerror("Error", f"Could not save WAV: {err}")

    def _update_summary(self):
        self.summary_text.config(state="normal")
        self.summary_text.delete("1.0", "end")
        if not self.committed_sentences:
            self.summary_text.insert("1.0", "(none)\n")
        else:
            for i, s in enumerate(self.committed_sentences, 1):
                self.summary_text.insert("end", f"{i}. {s}\n")
        self.summary_text.config(state="disabled")

    # ----------------- Emotion predict helper -----------------
    def predict_emotion_from_face(self, face_bgr):
        """
        face_bgr: cropped BGR face region
        returns (label, confidence)
        """
        if not self.emotion_enabled or self.emotion_model is None:
            return "", 0.0
        try:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(gray, (48, 48))
            inp = img.astype("float32") / 255.0
            # handle input shapes of model
            if len(self.emotion_model.input_shape) == 4:
                inp = np.expand_dims(inp, axis=(0, -1))
            else:
                inp = np.expand_dims(inp, axis=0)
            pred = self.emotion_model.predict(inp, verbose=0)[0]
            idx = int(np.argmax(pred))
            label = self.emotion_labels[idx] if idx < len(self.emotion_labels) else str(idx)
            conf = float(pred[idx])
            return label, conf
        except Exception as e:
            # don't crash main loop
            # print("[EMO_ERR]", e)
            return "", 0.0

    # ------------------ Frame processing / UI update ------------------
    def update_frame(self):
        try:
            frame = self.cam_worker.get_frame()
            if frame is None:
                # schedule next
                self.root.after(REFRESH_MS, self.update_frame)
                return

            latest_frame = frame.copy()
            # run keypoints & prediction on a downscaled frame for speed
            key, lm = extract_keypoints(latest_frame)

            pred_word = ""
            confidence = 0.0
            hand_present = False

            if key is not None:
                hand_present = True
                self.last_hand_seen_time = time.time()
                try:
                    x_in = key.reshape(1, -1)
                    pred = model.predict(x_in, verbose=0)[0]
                    idx = int(np.argmax(pred))
                    pred_word = classes[idx]
                    confidence = float(pred[idx])
                except Exception as e:
                    pred_word = ""
                    confidence = 0.0

                # stability tracking
                if pred_word == self.stable_word and pred_word != "":
                    self.stable_count += 1
                else:
                    self.stable_word = pred_word
                    self.stable_count = 1 if pred_word else 0

                # if "detected" (stable_count threshold) -> start hold-to-confirm
                if self.stable_count >= STABLE_FRAMES and pred_word:
                    # if new target, start hold timer
                    if self.hold_target_word != pred_word:
                        self.hold_target_word = pred_word
                        self.hold_started = time.time()
                    # if hold started long enough -> confirm (add to sentence)
                    elapsed = time.time() - (self.hold_started or time.time())
                    remain = HOLD_SECONDS - elapsed
                    # show overlay hold text
                    self.hold_text = f"HOLD to CONFIRM: {int(max(0, round(remain)))}s"
                    if elapsed >= HOLD_SECONDS:
                        with self.lock:
                            # add word only if last not same
                            if not self.sentence_current or self.sentence_current[-1] != pred_word:
                                self.sentence_current.append(pred_word)
                                self.session_events.append((time.time(), f"WORD_ADDED:{pred_word}:{confidence:.3f}"))
                                self.last_word_added_time = time.time()
                                # speak the word short async
                                tts.speak_async(pred_word)
                                # update sentence label
                                self.cur_sentence_var.set(" ".join(self.sentence_current))
                        # reset hold state to avoid duplicate adds immediately
                        self.hold_target_word = None
                        self.hold_started = None
                        self.stable_count = 0
                else:
                    # not yet stable or no pred
                    self.hold_text = ""
                    # reset hold if different or unstable
                    if pred_word != self.hold_target_word:
                        self.hold_target_word = None
                        self.hold_started = None

            else:
                # no hand
                self.hold_text = ""
                self.hold_target_word = None
                self.hold_started = None
                self.stable_word = ""
                self.stable_count = 0

            # speak-on-pause: auto speak current sentence after pause
            if self.sentence_current:
                if (time.time() - self.last_word_added_time) >= self.speak_on_pause_seconds and (time.time() - self.last_word_added_time) < (self.speak_on_pause_seconds + 0.5):
                    # speak the full current (non-blocking)
                    with self.lock:
                        txt = " ".join(self.sentence_current)
                        tts.speak_async(txt)
                        self.session_events.append((time.time(), f"AUTO_SPOKE_ON_PAUSE:{txt}"))

            # Update status text
            now = time.time()
            if not hand_present and (now - self.last_hand_seen_time) > 0.5:
                status = "STATUS: No Hand"
            else:
                if hand_present:
                    if self.stable_count >= STABLE_FRAMES:
                        status = "STATUS: Stable Word"
                    else:
                        status = "STATUS: Detecting"
                else:
                    status = "STATUS: Ready"
            self.status_var.set(status)

            # Draw AR overlay (neon rectangle + floating text)
            vis = latest_frame.copy()
            h, w, _ = vis.shape
            # draw floating text at top center of camera area
            if getattr(self, "hold_text", ""):
                cv2.putText(vis, self.hold_text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 200, 0), 3, cv2.LINE_AA)

            # if we have landmarks, draw neon rectangle and floating word near hand
            if lm is not None:
                try:
                    xs = [int(p.x * w) for p in lm.landmark]
                    ys = [int(p.y * h) for p in lm.landmark]
                    x1, x2 = max(min(xs) - 18, 0), min(max(xs) + 18, w - 1)
                    y1, y2 = max(min(ys) - 18, 0), min(max(ys) + 18, h - 1)
                    # neon box (multi-layered stroke)
                    for i, thickness in enumerate([6,4,2]):
                        color = (0, 230, 200) if i == 2 else (30, 160, 120)
                        cv2.rectangle(vis, (x1 - i, y1 - i), (x2 + i, y2 + i), color, thickness)
                    # floating text above hand (centered)
                    if self.sentence_current:
                        float_txt = " ".join(self.sentence_current)
                    else:
                        float_txt = self.stable_word.upper() if self.stable_word else ""
                    if float_txt:
                        tx = x1
                        ty = max(30, y1 - 20)
                        cv2.putText(vis, float_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 6, cv2.LINE_AA)
                        cv2.putText(vis, float_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 255, 240), 2, cv2.LINE_AA)
                except Exception:
                    pass

            # --------------------- Emotion: face detect + predict ---------------------
            # Run face detection + emotion inference at a lower frequency to save CPU
            self.frame_counter += 1
            if self.emotion_enabled and (self.frame_counter % self.EMO_INFER_EVERY == 0):
                try:
                    gray_full = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(48,48))
                    if len(faces) > 0:
                        # choose largest face
                        faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
                        (fx, fy, fw, fh) = faces[0]
                        # expand a bit
                        pad = int(0.15 * fw)
                        x0 = max(0, fx - pad)
                        y0 = max(0, fy - pad)
                        x1 = min(w - 1, fx + fw + pad)
                        y1 = min(h - 1, fy + fh + pad)
                        face_roi = latest_frame[y0:y1, x0:x1]
                        # predict emotion
                        emo_label, emo_conf = self.predict_emotion_from_face(face_roi)
                        if emo_label:
                            self.last_emotion = emo_label
                            self.emotion_conf = emo_conf
                        # draw face box & emotion overlay
                        try:
                            # rectangle
                            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 120, 40), 2)
                            # emotion text with emoji
                            emo_emoji = label_to_emoji(self.last_emotion)
                            txt = f"{self.last_emotion} {emo_emoji} {int(self.emotion_conf*100)}%"
                            # put text above face box (clamp)
                            tx = x0
                            ty = max(20, y0 - 10)
                            cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 5, cv2.LINE_AA)
                            cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 230, 140), 2, cv2.LINE_AA)
                        except Exception:
                            pass
                    else:
                        # no face found -> clear emotion after some time
                        # (keep last_emotion for a few frames)
                        pass
                except Exception as e:
                    # do not crash on emotion errors
                    # print("[EMO ERR]", e)
                    pass

            # center & resize for display area
            vis_small = cv2.resize(vis, (CAM_W, CAM_H))
            img = cv2.cvtColor(vis_small, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=im_pil)
            # keep reference to avoid GC
            self._imgtk = imgtk
            self.cam_label.configure(image=imgtk)

        except Exception as e:
            print("[UPDATE ERROR]", e)
            traceback.print_exc()

        # schedule next update
        self.root.after(REFRESH_MS, self.update_frame)

    def close(self):
        try:
            self.cam_worker.stop()
        except Exception:
            pass
        # stop any playing sound
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass

# ----------------- Run -----------------
def main():
    root = tk.Tk()
    # make window a comfortable size: left camera + right panel
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    # place window centered with appropriate size
    win_w = CAM_W + 420
    win_h = max(CAM_H + 60, 700)
    x = max(0, (screen_w - win_w) // 2)
    y = max(0, (screen_h - win_h) // 2)
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")
    app = SignARApp(root)

    def on_closing():
        if messagebox.askokcancel("Quit", "Quit SignAR?"):
            try:
                app.close()
            except Exception:
                pass
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    print("[APP] Ready.")
    root.mainloop()

if __name__ == "__main__":
    main()
