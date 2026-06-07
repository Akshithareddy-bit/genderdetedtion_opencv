from flask import Flask, render_template, Response
import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load Models
gender_model = load_model("models/gender_model.h5")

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

camera = cv2.VideoCapture(0)

IMG_SIZE = 128


def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            1.3,
            5
        )

        for (x, y, w, h) in faces:

            try:

                face = frame[y:y+h, x:x+w]

                # Gender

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

                pred = gender_model.predict(
                    gender_face,
                    verbose=0
                )[0]

                gender = (
                    "Male"
                    if np.argmax(pred) == 0
                    else "Female"
                )

                confidence = (
                    np.max(pred) * 100
                )

                # Name

                gray_face = cv2.cvtColor(
                    face,
                    cv2.COLOR_BGR2GRAY
                )

                gray_face = cv2.resize(
                    gray_face,
                    (IMG_SIZE, IMG_SIZE)
                )

                feature = gray_face.flatten()
                feature = feature.reshape(1, -1)

                pid = name_model.predict(
                    feature
                )[0]

                name = encoder.inverse_transform(
                    [pid]
                )[0]

                text = (
                    f"{name} | "
                    f"{gender} | "
                    f"{confidence:.2f}%"
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    text,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

            except:
                pass

        ret, buffer = cv2.imencode(
            '.jpg',
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=
        "multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/results")
def results():
    return render_template("results.html")


if __name__ == "__main__":
    app.run(debug=True)