import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# load model emotion
emotion_model = load_model("emotion_model.h5")

# label kelas emosi
EMOTIONS = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# buka webcam
cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # convert bgr to rgb
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # detect face
        results = face_detector.process(rgb)

        if results.detections:
            for detect in results.detections:
                # ambil bounding box
                box = detect.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x, y, w_box, h_box = int(box.xmin*w), int(box.ymin*h), int(box.width*w), int(box.height*h)

                face_crop = frame[y:y+h_box, x:x+w_box]

                if face_crop.size > 0:
                    face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    face_crop = cv2.resize(face_crop, (48, 48))

                    face_crop = face_crop.astype("float32") / 255.0
                    face_crop = np.expand_dims(face_crop, -1)    # (48,48,1)
                    face_crop = np.expand_dims(face_crop, 0)     # (1,48,48,1)

                    
                    preds = emotion_model.predict(face_crop)[0]
                    emotion = EMOTIONS[np.argmax(preds)]
                    
                    # tampilkan text
                    cv2.putText(frame, emotion, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

                # draw box mediapipe
                mp_draw.draw_detection(frame, detect)

        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1)&0xFF==27:
            break

cap.release()
cv2.destroyAllWindows()
