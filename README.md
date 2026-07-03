# PrivacyCam

**PrivacyCam** is a Python desktop application for privacy-preserving visual media processing. It detects faces in live webcam streams, images, and videos, then anonymizes them using configurable protection modes such as **blur**, **pixelate**, and **blackout**.

It was built as a portfolio project focused on **computer vision**, **privacy-preserving media processing**, and **real-time desktop application design**.

---

## Features

- Real-time **webcam face anonymization**
- **Image** face anonymization
- **Video** face anonymization
- Protection modes:
  - **Blur**
  - **Pixelate**
  - **Blackout**
- Desktop GUI built with **PySide6**
- Adjustable blur strength
- Video processing with progress feedback
- Experimental **virtual camera** support using `pyvirtualcam`

---

## Demo Overview

PrivacyCam supports three main workflows:

### 1. Webcam Mode
- Start the webcam
- Detect faces in real time
- Apply blur, pixelation, or blackout live
- Optionally enable experimental virtual camera output

### 2. Image Mode
- Open an image
- Process detected faces
- Save the anonymized result

### 3. Video Mode
- Open a video
- Process all frames
- Save the anonymized video output

---

## Tech Stack

- **Python**
- **OpenCV**
- **NumPy**
- **PySide6**
- **pyvirtualcam** (experimental virtual camera output)

---

## Project Structure

```text
PrivacyCam/
├── app/
│   ├── __init__.py
│   ├── detector.py
│   ├── gui.py
│   ├── image_mode.py
│   ├── main.py
│   ├── protector.py
│   ├── tracker.py
│   ├── utils.py
│   ├── video_mode.py
│   ├── virtual_camera.py
│   └── webcam.py
├── output/
├── samples/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt