
import cv2
import mediapipe as mp
import numpy as np

# Initialise MediaPipe
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Obtain all lip landmark indices
LIP_INDICES = sorted({
    index
    for connection in mp_face_mesh.FACEMESH_LIPS
    for index in connection
})


# Function to extract the mouth region
def extract_mouth(frame, landmarks):

    h, w = frame.shape[:2]

    # Convert normalised landmarks to pixel coordinates
    points = np.array([
        (
            int(landmarks.landmark[i].x * w),
            int(landmarks.landmark[i].y * h)
        )
        for i in LIP_INDICES
    ], dtype=np.int32)

    # Calculate mouth bounding box
    x, y, width, height = cv2.boundingRect(points)

    # Add extra space around the lips
    padding = 15

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(w, x + width + padding)
    y2 = min(h, y + height + padding)

    # Crop the mouth region
    mouth = frame[y1:y2, x1:x2]

    if mouth.size == 0:
        return None, None

    # Convert to grayscale
    mouth = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)

    # Resize to a fixed size
    mouth = cv2.resize(mouth, (96, 96))

    return mouth, (x1, y1, x2, y2)


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open webcam.")
    face_mesh.close()
    exit()

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Convert frame to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect facial landmarks
    results = face_mesh.process(rgb)

    # Blank output when no face is detected
    mouth = np.zeros((96, 96), dtype=np.uint8)

    if results.multi_face_landmarks:

        landmarks = results.multi_face_landmarks[0]

        extracted, box = extract_mouth(frame, landmarks)

        if extracted is not None:

            mouth = extracted

            x1, y1, x2, y2 = box

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    cv2.putText(
        frame,
        "ANAHATA | Mouth Extraction",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display original video
    cv2.imshow("ANAHATA", frame)

    # Enlarge mouth preview for visibility
    preview = cv2.resize(mouth, (288, 288))

    cv2.imshow("Mouth ROI", preview)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
face_mesh.close()
cv2.destroyAllWindows()
