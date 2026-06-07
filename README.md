# Gender Detection Web Application

## Overview

This project performs:

- Gender Detection using CNN
- Face Recognition using OpenCV + SVM
- Real-time webcam prediction
- Flask web deployment

---

## Features

### Dataset Collection

- Webcam image capture
- Face detection
- Automatic face cropping
- Save images by Name and Gender

### Gender Classification

- TensorFlow/Keras CNN
- Conv2D
- MaxPooling
- Dense Layers
- Dropout

### Name Recognition

- Face image feature extraction
- SVM Classifier
- Label Encoding

### Real-Time Detection

- Webcam Stream
- Face Detection
- Gender Prediction
- Name Recognition
- Confidence Score
- FPS Counter

### Flask Application

- Home Page
- Webcam Stream
- Live Predictions
- Results Page

---

## Project Structure

GenderDetectionProject/

app.py

capture_data.py

preprocess.py

train_gender_model.py

train_name_model.py

realtime_detection.py

models/

dataset/

outputs/

static/

templates/

---

## Installation

Create Virtual Environment

python -m venv venv

Activate

venv\Scripts\activate

Install Dependencies

pip install -r requirements.txt

---

## Dataset Collection

python capture_data.py

---

## Preprocessing

python preprocess.py

---

## Train Gender Model

python train_gender_model.py

---

## Train Name Model

python train_name_model.py

---

## Real-Time Detection

python realtime_detection.py

---

## Flask App

python app.py

Open:

http://127.0.0.1:5000

---

## Output Models

models/gender_model.h5

models/name_model.pkl

models/label_encoder.pkl

---

## Output Reports

outputs/plots/accuracy.png

outputs/plots/loss.png

outputs/reports/classification_report.txt