from picamera2 import Picamera2
import cv2
import numpy as np
import os
import csv
from datetime import datetime
import time

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

labels = np.load("labels.npy", allow_pickle=True).item()

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Attendance file
attendance_file = "attendance.csv"

# Store marked names to avoid duplicates
marked_names = set()

# Start camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration())
picam2.start()

time.sleep(2)

print("Press 'q' to quit")

while True:
    frame = picam2.capture_array()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if confidence < 85:
            name = labels[label]
        else:
            name = "Unknown"
        if name == "Unknown":
            continue

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"{name}", (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Mark attendancee
        if name != "Unknown" and name not in marked_names:
            now = datetime.now()
            date = now.strftime("%d-%m-%Y")
            time_now = now.strftime("%H:%M:%S")

            with open(attendance_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name, date, time_now])

            marked_names.add(name)
            print(f"{name} attendance marked")

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
picam2.stop()
