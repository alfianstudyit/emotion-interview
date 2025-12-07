# capture_emotion.py
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import os
from datetime import datetime
from tensorflow.keras.models import load_model

# CONFIG
MODEL_PATH = "emotion_model.h5"   # ganti sesuai file (.h5 / .hdf5)
OUTPUT_DIR = "sessions"           # tempat menyimpan CSV
EMOTIONS = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tambah input nama peserta
participant_name = input("Masukkan nama peserta: ").strip()
if not participant_name:
    participant_name = "Unknown"

# load model (compile False untuk safety)
emotion_model = load_model(MODEL_PATH, compile=False)

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Gagal buka webcam")

session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = os.path.join(OUTPUT_DIR, f"{participant_name}_{session_ts}.csv")

# buffer list untuk disimpan
rows = []

print(f"Mulai capture untuk peserta: {participant_name}")
print("Tekan 'q' untuk berhenti dan menyimpan sesi.")

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb)

        emotion_label = None
        if results.detections:
            # ambil deteksi pertama (anggap single person)
            det = results.detections[0]
            box = det.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y, w_box, h_box = int(box.xmin*w), int(box.ymin*h), int(box.width*w), int(box.height*h)

            # koreksi batas
            x, y = max(0, x), max(0, y)
            x2, y2 = min(w, x + w_box), min(h, y + h_box)

            face_crop = frame[y:y2, x:x2].copy()
            if face_crop.size > 0 and face_crop.shape[0] > 10 and face_crop.shape[1] > 10:
                face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                face_gray = cv2.resize(face_gray, (48,48))
                face_gray = face_gray.astype("float32") / 255.0
                face_gray = np.expand_dims(face_gray, -1)
                face_gray = np.expand_dims(face_gray, 0)
                preds = emotion_model.predict(face_gray)[0]
                idx = int(np.argmax(preds))
                emotion_label = EMOTIONS[idx]
                conf = float(preds[idx])

                # draw
                cv2.putText(frame, f"{emotion_label} {conf:.2f}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                mp_draw.draw_detection(frame, det)

        # waktu & simpan buffer (tambahkan kolom nama peserta)
        timestamp = datetime.now().isoformat(timespec='milliseconds')
        rows.append({
            "participant": participant_name,
            "timestamp": timestamp,
            "emotion": emotion_label if emotion_label else "NoFace"
        })

        # show
        cv2.imshow("Emotion Capture (press q to stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Save CSV
df = pd.DataFrame(rows)
df.to_csv(csv_path, index=False)
print(f"Sesi disimpan: {csv_path}")
