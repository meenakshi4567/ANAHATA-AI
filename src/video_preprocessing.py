
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT / "data/raw/sample.mp4"
OUTPUT_PATH = ROOT / "data/processed/sample.npy"
PREVIEW_PATH = ROOT / "outputs/mouth_preview.mp4"

# Configuration
IMAGE_SIZE = 96

# Initialise MediaPipe
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Get lip landmark indices
LIP_INDICES = sorted({
    index
    for connection in mp_face_mesh.FACEMESH_LIPS
    for index in connection
})


def extract_mouth(frame, landmarks):

    h, w = frame.shape[:2]

    # Convert landmarks into pixel coordinates
    points = np.array([
        (
            int(landmarks.landmark[i].x * w),
            int(landmarks.landmark[i].y * h)
        )
        for i in LIP_INDICES
    ], dtype=np.int32)

    # Find mouth bounding box
    x, y, width, height = cv2.boundingRect(points)

    # Create a square crop with proportional padding
    size = int(max(width, height) * 1.5)

    cx = x + width // 2
    cy = y + height // 2

    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)

    x2 = min(w, cx + size // 2)
    y2 = min(h, cy + size // 2)

    mouth = frame[y1:y2, x1:x2]

    if mouth.size == 0:
        return None

    # Convert to grayscale
    mouth = cv2.cvtColor(
        mouth, cv2.COLOR_BGR2GRAY
    )

    # Resize to 96 x 96
    mouth = cv2.resize(
        mouth, (IMAGE_SIZE, IMAGE_SIZE)
    )

    return mouth


# Open recorded video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    face_mesh.close()
    raise RuntimeError("Unable to open sample.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0

# Create output directories
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

# Create preview video writer
writer = cv2.VideoWriter(
    str(PREVIEW_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (IMAGE_SIZE, IMAGE_SIZE)
)

if not writer.isOpened():
    cap.release()
    face_mesh.close()
    raise RuntimeError("Unable to create preview video")

mouth_frames = []

total_frames = 0
detected_frames = 0
missing_frames = 0

previous_mouth = None

print("ANAHATA | Processing video...")

try:
    while True:

        success, frame = cap.read()

        if not success:
            break

        total_frames += 1

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Detect face landmarks
        results = face_mesh.process(rgb)

        mouth = None

        if results.multi_face_landmarks:

            landmarks = results.multi_face_landmarks[0]

            mouth = extract_mouth(frame, landmarks)

        if mouth is not None:

            detected_frames += 1
            previous_mouth = mouth.copy()

        else:

            missing_frames += 1

            # Preserve sequence timing
            if previous_mouth is not None:
                mouth = previous_mouth.copy()
            else:
                mouth = np.zeros(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    dtype=np.uint8
                )

        # Normalise pixels to range 0-1
        normalised = mouth.astype(np.float32) / 255.0

        mouth_frames.append(normalised)

        # Save visual preview
        preview = cv2.cvtColor(
            mouth, cv2.COLOR_GRAY2BGR
        )

        writer.write(preview)

finally:
    cap.release()
    writer.release()
    face_mesh.close()

if not mouth_frames or detected_frames == 0:
    raise RuntimeError("No valid mouth sequence extracted")

# Convert frames into a NumPy array
mouth_sequence = np.array(
    mouth_frames, dtype=np.float32
)

# Add channel dimension
mouth_sequence = np.expand_dims(
    mouth_sequence, axis=-1
)

# Save processed sequence
np.save(OUTPUT_PATH, mouth_sequence)

# Display processing results
print("\nProcessing completed!")
print("Total frames:", total_frames)
print("Detected frames:", detected_frames)
print("Missing frames:", missing_frames)
print("FPS:", fps)

print(
    "Detection rate:",
    round(detected_frames / total_frames * 100, 2),
    "%"
)

print("Array shape:", mouth_sequence.shape)
print("Data type:", mouth_sequence.dtype)
print("Minimum pixel value:", mouth_sequence.min())
print("Maximum pixel value:", mouth_sequence.max())

print("\nSequence saved:", OUTPUT_PATH)
print("Preview saved:", PREVIEW_PATH)
