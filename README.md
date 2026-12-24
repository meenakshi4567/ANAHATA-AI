
# ANAHATA — अनाहत

### Beyond Audible Sound

ANAHATA is a deep learning-based visual speech recognition
project that aims to transcribe spoken language from silent
video recordings using computer vision and temporal
sequence modelling.

## Project Objectives

- Real-time facial landmark and lip tracking
- Automated mouth region extraction
- Video preprocessing and temporal sequence generation
- Deep learning-based visual speech recognition
- Silent video transcription
- Automatic subtitle generation

## Current Implementation

- Real-time lip tracking using MediaPipe Face Mesh
- Mouth Region of Interest (ROI) extraction
- Grayscale image conversion
- 96 x 96 image resizing
- Pixel normalisation
- Temporal sequence extraction using NumPy
- Processed mouth video generation

## Proposed Architecture

Input Video
→ Facial Landmark Detection
→ Mouth ROI Extraction
→ Video Preprocessing
→ 3D CNN
→ BiLSTM
→ CTC Decoder
→ Text Transcription

## Technology Stack

- Python 3.11
- OpenCV
- MediaPipe
- NumPy
- PyTorch (planned)
- Streamlit (planned)

## Installation

pip install -r requirements.txt

## Usage

Real-time lip tracking:

python src/lip_tracking.py

Mouth region extraction:

python src/mouth_extraction.py

Video preprocessing:

Place a consented sample video at data/raw/sample.mp4.

python src/video_preprocessing.py

## Project Status

Under active development.

The computer vision preprocessing pipeline has been
implemented. Deep learning model training and speech
recognition are upcoming milestones.

## Responsible Use

ANAHATA is intended for accessibility, educational
and research applications using consented recordings.
Visual speech recognition predictions may be inaccurate.

## Author

Meenakshi Vedala
