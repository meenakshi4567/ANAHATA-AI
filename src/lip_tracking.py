
import cv2
import mediapipe as mp

# Initialise MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open webcam.")
    face_mesh.close()
    exit()

while True:

    # Capture a frame
    success, frame = cap.read()

    if not success:
        break

    # Flip the frame for a mirror effect
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect facial landmarks
    results = face_mesh.process(rgb_frame)

    # Check whether a face is detected
    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # Draw only the lip landmarks
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_LIPS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2
                )
            )

    # Display project name
    cv2.putText(
        frame,
        "ANAHATA | Real-Time Lip Tracking",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display the video
    cv2.imshow("ANAHATA", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
face_mesh.close()
cv2.destroyAllWindows()
