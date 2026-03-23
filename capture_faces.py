from picamera2 import Picamera2
import cv2
import os
import time

# ===== SETTINGS =====
person_name = "unknown"
dataset_path = "dataset"
max_images = 150
# ====================

# Create folder
person_path = os.path.join(dataset_path, person_name)
os.makedirs(person_path, exist_ok=True)

# Load Haarcascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Start Picamera2
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration())
picam2.start()

time.sleep(2)

count = 0

print("Camera started...")
print("Press 'q' to quit")

while True:
    frame = picam2.capture_array()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        file_name = os.path.join(person_path, f"{count}.jpg")
        cv2.imwrite(file_name, face)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        print(f"Captured Image {count}")

    cv2.imshow("Dataset Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= max_images:
        break

cv2.destroyAllWindows()
picam2.stop()

print("Dataset collection completed!")
