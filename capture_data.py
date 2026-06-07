import cv2
import os

# Load Haar Cascade Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# User Inputs
name = input("Enter Name: ").strip()
gender = input("Enter Gender (Male/Female): ").strip().capitalize()

# Validate gender
if gender not in ["Male", "Female"]:
    print("Invalid Gender!")
    exit()

# Create folder structure
save_dir = os.path.join("dataset", gender, name)
os.makedirs(save_dir, exist_ok=True)

# Open Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to access webcam.")
    exit()

count = 0
max_images = 100

print("\nCollecting images...")
print("Press Q to stop.\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        # Resize face
        face = cv2.resize(face, (128, 128))

        # Save image
        filename = os.path.join(save_dir, f"{count}.jpg")
        cv2.imwrite(filename, face)

        count += 1

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}/{max_images}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if count >= max_images:
            break

    cv2.imshow("Dataset Collection", frame)

    key = cv2.waitKey(1)

    if key == ord('q') or count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nDataset saved in:")
print(save_dir)
print(f"Total Images Collected: {count}")