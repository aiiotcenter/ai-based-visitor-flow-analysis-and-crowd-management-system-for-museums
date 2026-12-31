
# AI-Based Visitor Flow Analysis and Crowd Management System for Museums

## Project Overview

This graduation project presents an AI-based system designed to analyze visitor movement and monitor crowd density in museums using computer vision and deep learning.

The system detects, tracks, and counts visitors, generates crowd density heatmaps, identifies crowded areas, and analyzes visitor movement between predefined museum zones.

The project also includes a web-based application that allows users to upload museum footage, perform automated video analysis, monitor visitor statistics, and download the analysis results through an interactive dashboard.

## Dataset

A custom museum dataset was created using footage collected from 15 museum videos.

| Dataset Information | Value |
|---|---:|
| Total Images | 4,030 |
| Person Annotations | 25,313 |
| Training Images | 2,821 |
| Validation Images | 806 |
| Test Images | 403 |

The dataset was automatically annotated and manually reviewed to improve annotation quality. The dataset was split by source video to prevent frame-level data leakage between subsets.

## Model Comparison

Two object detection models were trained and evaluated using the same museum dataset.

| Metric | YOLO11n | Faster R-CNN |
|---|---:|---:|
| Precision | 84.23% | 65.76% |
| Recall | 88.04% | 91.92% |
| F1-Score | 86.09% | 76.67% |
| mAP@50 | 91.90% | 90.72% |
| mAP@50-95 | 67.99% | 61.94% |
| Counting MAE | 0.85 | 2.33 |
| Inference Time | 14.08 ms | 43.49 ms |
| Detection FPS | 71.01 | 22.99 |
| Model Size | 5.23 MiB | 158.03 MiB |

YOLO11n was selected as the primary detection model because of its detection performance, lower counting error, smaller model size, and faster inference speed.

## System Features

### Crowd Management

- Person detection and counting
- Multi-object tracking with individual tracking IDs
- Crowd density heatmap visualization
- Crowd level classification
- Crowd management alerts
- Statistical dashboards and CSV reports

### Zone-Based Visitor Flow Analysis

- Zone occupancy monitoring
- Visitor transition analysis
- Estimated dwell time analysis
- Movement analysis between predefined zones

### Web Application

- Video upload with drag-and-drop support
- Original video preview
- Automated video analysis
- Analysis progress monitoring
- Analysis cancellation
- Side-by-side original and analyzed video playback
- Frame-level visitor statistics synchronized with analyzed video playback
- Current, average, and peak visitor counts
- Crowd density classification
- Analysis performance statistics
- Analyzed video download
- Analytics CSV download
- Light and dark themes
- Persistent theme preference
- Responsive dashboard layout

## Web Application Architecture

The application consists of a React frontend and a FastAPI backend.

The frontend provides video upload, analysis controls, video playback, and visitor statistics.

The backend processes uploaded videos using the trained YOLO11n model and BoT-SORT tracking. It generates annotated videos, crowd density heatmaps, and frame-level analytics.

GPU acceleration is used when a compatible CUDA-enabled environment is available.

The application runs locally and does not require external AI APIs, cloud services, or a database.

Zone-based visitor flow analysis is available separately through the research notebooks and demonstration videos.

## Technologies

### Artificial Intelligence and Computer Vision

- Python
- PyTorch
- Torchvision
- Ultralytics YOLO11
- Faster R-CNN
- BoT-SORT
- ByteTrack
- OpenCV
- CLIP
- NumPy
- Pandas
- Matplotlib

### Web Application

- React
- Vite
- JavaScript
- CSS
- FastAPI
- Uvicorn
- FFmpeg

### Development and Research

- Google Colab
- Google Drive
- Visual Studio Code
- Flask
- Git
- GitHub

## Project Structure

    graduation_project/
    |
    |-- backend/
    |   |-- analysis.py
    |   |-- main.py
    |
    |-- frontend/
    |   |-- public/
    |   |-- src/
    |   |   |-- App.jsx
    |   |   |-- App.css
    |   |   |-- index.css
    |   |   |-- main.jsx
    |   |-- index.html
    |   |-- package.json
    |   |-- package-lock.json
    |
    |-- configs/
    |-- demo/
    |-- models/
    |   |-- best.pt
    |-- notebooks/
    |-- results/
    |   |-- model_comparison/
    |   |-- crowd_management/
    |   |-- visitor_flow/
    |
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

The backend creates runtime upload and output directories for video processing. These directories are excluded from version control.

The Faster R-CNN model weights are not included in the repository because of their file size.

## Installation

### Prerequisites

- Python 3.13
- Node.js and npm
- Git
- NVIDIA GPU with compatible CUDA support (recommended)

### 1. Clone the Repository

Clone the repository and open the project directory in Visual Studio Code.

### 2. Create a Python Virtual Environment

Open a PowerShell terminal in the project root directory.

    python -m venv .venv

Activate the virtual environment.

    .\.venv\Scripts\Activate.ps1

### 3. Install PyTorch

For the CUDA 12.6 environment used during local development:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

For other hardware configurations, install the appropriate PyTorch version from the official PyTorch website.

### 4. Install Python Dependencies

    python -m pip install -r requirements.txt

### 5. Install Frontend Dependencies

    cd frontend
    npm ci

## Running the Web Application

The backend and frontend must run in separate terminals.

### Terminal 1: Start the Backend

From the project root directory, activate the virtual environment.

    .\.venv\Scripts\Activate.ps1

Start the FastAPI server.

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log

Backend address:

    http://127.0.0.1:8000

### Terminal 2: Start the Frontend

From the project root directory:

    cd frontend
    npm run dev

Open the application in a web browser:

    http://localhost:5173

## Using the Application

1. Upload a museum video using the file browser or drag-and-drop area.
2. Preview the original video.
3. Click Start Analysis.
4. Monitor the analysis progress.
5. Wait for video processing to complete.
6. Play the analyzed video and observe the synchronized visitor statistics.
7. Review the crowd density visualization and analysis performance.
8. Download the analyzed video or analytics CSV file.

The interface also allows users to cancel an ongoing analysis and switch between light and dark themes.

## Demonstrations

### Crowd Management

The system detects and tracks museum visitors, displays the current visitor count, visualizes crowd density, and generates crowd level alerts.

Video: `demo/final_crowd_management.mp4`

### Visitor Flow Analysis

The system analyzes visitor movement between predefined zones using fixed-camera museum footage.

Video: `demo/zone_based_visitor_flow.mp4`

## Execution Environment

### Research and Model Training

The notebooks were developed using Google Colab with Google Drive storage. Model training and evaluation were performed using GPU acceleration.

The notebooks retain their original Google Drive paths. Local execution requires adapting these paths and providing the required dataset and model files.

### Local Web Application

The web application was developed and tested using the following environment:

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Python | 3.13.3 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU |
| GPU Memory | 4 GB |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| Ultralytics | 8.4.236 |
| FastAPI | 0.168.0 |
| React | 19.3.1 |
| Vite | 8.4.0 |

## Limitations

Tracking IDs may change due to occlusion or missed detections.

Crowd density is estimated in image space rather than physical units. Crowd alert thresholds are experimental, and zone-based movement and dwell time results depend on tracking continuity.

The tracking configuration was optimized using a short demonstration video and has not been independently validated across additional museum environments.

Video processing speed depends on hardware capabilities, video resolution, frame rate, and scene complexity.

The current application processes uploaded videos and does not provide live camera monitoring.

The peak visitor count represents the maximum number of simultaneously detected visitors, rather than the total number of unique visitors throughout the video.

The web application is designed for local execution.

## Conclusion

This project demonstrates how artificial intelligence and computer vision can support museum visitor monitoring, crowd management, and data-driven visitor flow analysis.

By combining trained object detection models, multi-object tracking, crowd density visualization, and an interactive web application, the project provides a practical approach to analyzing museum footage and presenting visitor analytics.

## Author

Selda Koç

Artificial Intelligence Engineering

Near East University

2026
