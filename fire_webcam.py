import cv2
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("best.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not available!")
    exit()

print("🔥 Fire Detection Started")
print("Press Q to stop")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera")
        break

    # YOLO Fire Detection
    results = model.predict(
        source=frame,
        conf=0.40,
        verbose=False
    )

    # Draw bounding boxes and labels
    annotated_frame = results[0].plot()

    # Display live webcam
    cv2.imshow(
        "🔥 LIVE FIRE DETECTION SYSTEM",
        annotated_frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
cap.release()
cv2.destroyAllWindows()