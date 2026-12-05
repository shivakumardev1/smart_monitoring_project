import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import time

import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from ultralytics import YOLO
import pygame

# ------------------- AUDIO SETUP -------------------
pygame.mixer.init()
SOUNDS = {
    "sleep": pygame.mixer.Sound("alarm.mp3"),       # Sleep alarm
    "facehide": pygame.mixer.Sound("faudio.mp3"),   # Face hidden/covered alarm
    "phone": pygame.mixer.Sound("paudio.mp3"),      # Phone alarm
}
SOUNDS["facehide"].set_volume(1.0)

# Higher number = more important. A more important alarm interrupts a less important one.
PRIORITY = {"phone": 1, "sleep": 2, "facehide": 3}

# (text, colour) shown on screen for each alarm
WARNINGS = {
    "facehide": ("DONT COVER YOUR FACE!", (0, 0, 255)),
    "sleep": ("WAKE UP & STUDY!", (0, 0, 255)),
    "phone": ("PUT THE PHONE AWAY!", (0, 165, 255)),
}

alarm_channel = pygame.mixer.Channel(0)  # All alarms share one channel
current_playing = None                   # 'sleep', 'facehide', 'phone', or None

# ------------------- CAMERA & MODELS -------------------
cap = cv2.VideoCapture(0)
face_detector = FaceMeshDetector(maxFaces=1)
phone_detector = YOLO("yolov8n.pt")  # COCO pre-trained lightweight model
classNames = phone_detector.names

# Landmark indices for sleep detection
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
FACE_LEFT = 130
FACE_RIGHT = 243

# Thresholds are in SECONDS, so they behave the same on slow and fast computers
EYE_RATIO_CLOSED = 11.0
SLEEP_SECONDS = 1.0   # Eyes closed this long -> sleep alarm
COVER_SECONDS = 1.0   # Face missing this long -> face-hidden alarm

eyes_closed_since = None
face_missing_since = None

while True:
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)
    now = time.time()

    # ------------------- 1. SLEEP & FACE COVER DETECTION -------------------
    img, faces = face_detector.findFaceMesh(img, draw=False)
    is_sleepy = False
    is_face_covered = False

    if faces:
        face_missing_since = None
        face = faces[0]

        eye_dist, _ = face_detector.findDistance(face[LEFT_EYE_TOP], face[LEFT_EYE_BOTTOM])
        face_dist, _ = face_detector.findDistance(face[FACE_LEFT], face[FACE_RIGHT])
        ratio = (eye_dist / face_dist) * 100 if face_dist else 0

        if ratio < EYE_RATIO_CLOSED:
            if eyes_closed_since is None:
                eyes_closed_since = now
            is_sleepy = (now - eyes_closed_since) >= SLEEP_SECONDS
        else:
            eyes_closed_since = None

        cvzone.putTextRect(img, f"Eye Ratio: {int(ratio)}", (30, 40), scale=1, thickness=1)
    else:
        eyes_closed_since = None
        if face_missing_since is None:
            face_missing_since = now
        missing_for = now - face_missing_since
        is_face_covered = missing_for >= COVER_SECONDS

        cvzone.putTextRect(img, f"No face: {missing_for:.1f}s", (30, 40), scale=1, thickness=1)

    # ------------------- 2. PHONE DETECTION -------------------
    results = phone_detector.predict(img, stream=True, verbose=False)
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if classNames[cls_id] == "cell phone" and conf > 0.5:
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cvzone.putTextRect(img, f"Phone detected! {int(conf * 100)}%",
                                   (x1, max(y1 - 10, 30)), scale=1, thickness=1,
                                   colorR=(255, 0, 255))

    # ------------------- 3. ALARM LOGIC & DISPLAY -------------------
    if is_face_covered:
        wanted = "facehide"
    elif is_sleepy:
        wanted = "sleep"
    elif phone_detected:
        wanted = "phone"
    else:
        wanted = None

    if not alarm_channel.get_busy():
        current_playing = None

    if wanted is not None:
        # Start the alarm if nothing is playing, or interrupt a less important one
        if current_playing is None or PRIORITY[wanted] > PRIORITY[current_playing]:
            alarm_channel.play(SOUNDS[wanted])
            current_playing = wanted

    # Show the warning for the current problem, or for the alarm still finishing
    shown = wanted or current_playing
    if shown:
        text, colour = WARNINGS[shown]
        cvzone.putTextRect(img, text, (50, 100), scale=2, thickness=3, colorR=colour)

    cv2.imshow("Smart Study Monitor", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pygame.mixer.quit()
cv2.destroyAllWindows()