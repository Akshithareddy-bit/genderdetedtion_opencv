import cv2
import time
import joblib
import numpy as np

from tensorflow.keras.models import load_model

# Load Models

gender_model = load_model(
    "models/gender_model.h5"
)

name_model = joblib.load(
    "models/name_model.pkl"
)

encoder = joblib.load(
    "models/label_encoder.pkl"
)

# Face Detector

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Webcam

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

IMG_SIZE = 128

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50,50)
    )

    for (x,y,w,h) in faces:

        face = frame[y:y+h, x:x+w]

        try:

            # Gender Prediction

            gender_face = cv2.resize(
                face,
                (IMG_SIZE, IMG_SIZE)
            )

            gender_face = (
                gender_face.astype("float32")
                / 255.0
            )

            gender_face = np.expand_dims(
                gender_face,
                axis=0
            )

            gender_pred = gender_model.predict(
                gender_face,
                verbose=0
            )[0]

            gender_idx = np.argmax(
                gender_pred
            )

            gender = (
                "Male"
                if gender_idx == 0
                else "Female"
            )

            gender_conf = (
                np.max(gender_pred)
                * 100
            )

            # Name Prediction

            name_face = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2GRAY
            )

            name_face = cv2.resize(
                name_face,
                (IMG_SIZE, IMG_SIZE)
            )

            feature = name_face.flatten()

            feature = feature.reshape(1,-1)

            person_id = name_model.predict(
                feature
            )[0]

            name = encoder.inverse_transform(
                [person_id]
            )[0]

            # Draw

            cv2.rectangle(
                frame,
                (x,y),
                (x+w,y+h),
                (0,255,0),
                2
            )

            text = (
                f"{name} | "
                f"{gender} | "
                f"{gender_conf:.2f}%"
            )

            cv2.putText(
                frame,
                text,
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

        except Exception as e:
            print(e)

    # FPS

    current_time = time.time()

    fps = (
        1 /
        (current_time - prev_time)
        if prev_time != 0
        else 0
    )

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow(
        "Gender & Name Detection",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()