import os
import cv2
import joblib
import numpy as np

from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

DATASET_DIR = "dataset"
MODEL_DIR = "models"

X = []
y = []

IMG_SIZE = 128

print("Loading face dataset...")

for gender in ["Male", "Female"]:

    gender_path = os.path.join(DATASET_DIR, gender)

    if not os.path.exists(gender_path):
        continue

    for person in os.listdir(gender_path):

        person_path = os.path.join(
            gender_path,
            person
        )

        for img_name in os.listdir(person_path):

            img_path = os.path.join(
                person_path,
                img_name
            )

            try:

                img = cv2.imread(
                    img_path,
                    cv2.IMREAD_GRAYSCALE
                )

                if img is None:
                    continue

                img = cv2.resize(
                    img,
                    (IMG_SIZE, IMG_SIZE)
                )

                feature = img.flatten()

                X.append(feature)
                y.append(person)

            except Exception as e:
                print("Error:", e)

X = np.array(X)

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("Training Name Recognition Model...")

model = SVC(
    kernel="linear",
    probability=True
)

model.fit(X, y_encoded)

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    model,
    "models/name_model.pkl"
)

joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

print("Name Model Saved.")