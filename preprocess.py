import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

DATASET_PATH = "dataset"
OUTPUT_PATH = "processed_data"

IMG_SIZE = 128

X = []
y = []

gender_map = {
    "Male": 0,
    "Female": 1
}

print("Loading dataset...")

for gender in ["Male", "Female"]:

    gender_folder = os.path.join(DATASET_PATH, gender)

    if not os.path.exists(gender_folder):
        continue

    for person in os.listdir(gender_folder):

        person_folder = os.path.join(gender_folder, person)

        for img_name in os.listdir(person_folder):

            img_path = os.path.join(person_folder, img_name)

            try:
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                img = img.astype("float32") / 255.0

                X.append(img)
                y.append(gender_map[gender])

            except Exception as e:
                print("Error:", e)

X = np.array(X)
y = np.array(y)

print("Total Images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

os.makedirs(OUTPUT_PATH, exist_ok=True)

np.save(os.path.join(OUTPUT_PATH, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_PATH, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_PATH, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_PATH, "y_test.npy"), y_test)

print("Preprocessing completed.")
print("Files saved in processed_data/")