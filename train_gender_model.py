import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

from tensorflow.keras.utils import to_categorical
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Load Data

X_train = np.load("processed_data/X_train.npy")
X_test = np.load("processed_data/X_test.npy")

y_train = np.load("processed_data/y_train.npy")
y_test = np.load("processed_data/y_test.npy")

# One Hot Encoding

y_train_cat = to_categorical(y_train, 2)
y_test_cat = to_categorical(y_test, 2)

# CNN Model

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(128,128,3)
    )
)

model.add(MaxPooling2D((2,2)))

model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D((2,2)))

model.add(
    Conv2D(
        128,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(2, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train

history = model.fit(
    X_train,
    y_train_cat,
    validation_data=(X_test, y_test_cat),
    epochs=20,
    batch_size=16
)

# Save Model

os.makedirs("models", exist_ok=True)

model.save("models/gender_model.h5")

print("Model Saved.")

# Evaluation

loss, accuracy = model.evaluate(
    X_test,
    y_test_cat
)

print("Accuracy:", accuracy)

# Predictions

predictions = model.predict(X_test)

predictions = np.argmax(
    predictions,
    axis=1
)

# Reports

cm = confusion_matrix(
    y_test,
    predictions
)

report = classification_report(
    y_test,
    predictions,
    target_names=["Male","Female"]
)

os.makedirs("outputs/reports", exist_ok=True)

with open(
    "outputs/reports/classification_report.txt",
    "w"
) as f:
    f.write(report)

print(report)

print("Confusion Matrix")
print(cm)

# Accuracy Plot

os.makedirs("outputs/plots", exist_ok=True)

plt.figure(figsize=(8,5))

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.legend()

plt.title("Accuracy")

plt.savefig(
    "outputs/plots/accuracy.png"
)

plt.close()

# Loss Plot

plt.figure(figsize=(8,5))

plt.plot(
    history.history["loss"],
    label="Train Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.legend()

plt.title("Loss")

plt.savefig(
    "outputs/plots/loss.png"
)

plt.close()

print("Training Complete.")