import cv2
import os
import pandas as pd
from datetime import datetime

# ==============================
# Initialize Camera (Bookworm Compatible)
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not cap.isOpened():
    print("? Camera not opened")
    exit()

print("? Camera started successfully")
print("Press 's' to save attendance")
print("Press 'q' to quit")

# ==============================
# Create attendance folder/file
# ==============================
if not os.path.exists("attendance"):
    os.makedirs("attendance")

file_path = "attendance/attendance.csv"

if not os.path.exists(file_path):
    df = pd.DataFrame(columns=["Name", "Time"])
    df.to_csv(file_path, index=False)

# ==============================
# Load Haar Cascade Face Detector
# ==============================
face_cascade = cv2.CascadeClassifier(
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
)

# ==============================
# Main Loop
# ==============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("? Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Attendance System", frame)

    key = cv2.waitKey(1)

    # Press 's' to save attendance
    if key == ord('s'):
        name = input("Enter Name: ")
        time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        new_entry = pd.DataFrame([[name, time_now]], columns=["Name", "Time"])
        new_entry.to_csv(file_path, mode='a', header=False, index=False)

        print(f"? Attendance saved for {name}")

    # Press 'q' to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("? Program Closed")
