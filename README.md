# Pattern Detection and Overlay in Video with SIFT

This project implements a computer vision system for **real-time pattern detection on a video stream** using the **SIFT** (*Scale-Invariant Feature Transform*) algorithm. Once a pattern is identified in the scene, the system computes its perspective (homography) and **dynamically overlays an image** aligned onto it.

## Prerequisites

* Python 3.8 or higher.
* Connected webcam (or configured video source).

## Expected Project Structure

To ensure the association between patterns and overlays works properly, make sure to keep the folders organized as follows:

```text
sift_project/
├── patterns/          # Reference images (patterns to detect)
├── images/            # Overlay images (must match filenames in patterns/)
├── sift_webcam.py     # Main execution script
├── requirements.txt   # Project dependencies
└── README.md          # Documentation
```

## Installation and Usage Guide

Follow these steps to set up and run the project:

### 1. Install dependencies

Install the required libraries (such as OpenCV and NumPy) by running the following command in your terminal:

```bash
pip install -r requirements.txt
```

### 2. Add search patterns

Copy the images of the objects, markers, or patterns you want the system to recognize into the `patterns/` folder.

### 3. Add overlay images

Place the images that will be projected onto the detected patterns inside the `images/` folder.

> **Important note:** Each image in `images/` **must have the exact same filename** as its corresponding pattern in `patterns/` (for example: `patterns/marker1.jpg` and `images/marker1.png`).

### 4. Run the program

Start the video capture and the detection engine by running the main script:

```bash
python sift_webcam.py
```
