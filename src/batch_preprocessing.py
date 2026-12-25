
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "data/processed/metadata.csv"

OUTPUT_DIR = ROOT / "data/processed/grid/s1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
IMAGE_SIZE = 96
TARGET_FRAMES = 75
MIN_DETECTION_RATE = 0.90

# Initially process only 10 videos
MAX_SAMPLES = None  # Set to None to process all samples

mp_face_mesh = mp.solutions.face_mesh

LIP_INDICES = sorted({
    index
    for connection in mp_face_mesh.FACEMESH_LIPS
    for index in connection
})


# Extract mouth region
def extract_mouth(frame, landmarks):

    h, w = frame.shape[:2]

    points = np.array([
        (
            int(landmarks.landmark[i].x * w),
            int(landmarks.landmark[i].y * h)
        )
        for i in LIP_INDICES
    ], dtype=np.int32)

    x, y, width, height = cv2.boundingRect(points)

    size = max(2, int(max(width, height) * 1.5))

    cx = x + width // 2
    cy = y + height // 2

    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)

    x2 = min(w, cx + size // 2)
    y2 = min(h, cy + size // 2)

    mouth = frame[y1:y2, x1:x2]

    if mouth.size == 0:
        return None

    mouth = cv2.cvtColor(
        mouth, cv2.COLOR_BGR2GRAY
    )

    mouth = cv2.resize(
        mouth, (IMAGE_SIZE, IMAGE_SIZE)
    )

    return mouth


# Process a single video
def process_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None, 0

    frames = []
    detected = 0

    previous_mouth = None

    # Reset tracking for every new video
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = face_mesh.process(rgb)

                mouth = None

                if results.multi_face_landmarks:

                    landmarks = (
                        results.multi_face_landmarks[0]
                    )

                    mouth = extract_mouth(
                        frame, landmarks
                    )

                if mouth is not None:

                    detected += 1
                    previous_mouth = mouth.copy()

                elif previous_mouth is not None:

                    mouth = previous_mouth.copy()

                else:

                    mouth = np.zeros(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        dtype=np.uint8
                    )

                frames.append(mouth)

        finally:
            cap.release()

    if not frames:
        return None, 0

    detection_rate = detected / len(frames)

    # Reject poor-quality samples
    if detection_rate < MIN_DETECTION_RATE:
        return None, detection_rate

    # Convert frames into NumPy array
    sequence = np.array(frames, dtype=np.uint8)

    # Resample to exactly 75 frames
    indices = np.linspace(
        0,
        len(sequence) - 1,
        TARGET_FRAMES
    ).round().astype(int)

    sequence = sequence[indices]

    # Add grayscale channel dimension
    sequence = np.expand_dims(sequence, axis=-1)

    return sequence, detection_rate


# Read metadata
with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = list(csv.DictReader(file))


# Select initial test samples
if MAX_SAMPLES is not None:
    records = records[:MAX_SAMPLES]

successful = 0
failed = 0

start_time = time.time()

print("\nANAHATA | Batch Preprocessing")
print("-" * 45)
print("Videos selected:", len(records))


# Process videos one by one
for i, record in enumerate(records, start=1):

    sample_id = record["sample_id"]

    video_path = ROOT / record["video_path"]

    output_path = OUTPUT_DIR / f"{sample_id}.npy"

    sequence, detection_rate = process_video(
        video_path
    )

    if sequence is None:

        failed += 1

        print(
            f"[{i}/{len(records)}] "
            f"{sample_id} | FAILED | "
            f"Detection: {detection_rate:.2%}"
        )

        continue

    np.save(output_path, sequence)

    successful += 1

    print(
        f"[{i}/{len(records)}] "
        f"{sample_id} | SUCCESS | "
        f"Detection: {detection_rate:.2%} | "
        f"Shape: {sequence.shape}"
    )


# Final summary
elapsed = time.time() - start_time

print("\nPreprocessing completed!")
print("-" * 45)

print("Successful samples:", successful)
print("Failed samples:", failed)

print("Time taken:", round(elapsed, 2), "seconds")

print("Output directory:", OUTPUT_DIR)
