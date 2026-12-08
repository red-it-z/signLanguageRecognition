
import cv2
import mediapipe as mp
import numpy as np
import time

# 1. Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

LINE_COLOR = (128, 0, 128)  
DOT_COLOR = (180, 105, 255)  

# 2. Define hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# 3. Configure the model
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# 4. Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

# 5. Create the hand landmarker
with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Failed to capture frame")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Create MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        # Timestamp in milliseconds
        timestamp = time.monotonic_ns() // 1_000_000

        # Detect hands
        results = landmarker.detect_for_video(
            mp_image, timestamp
        )

        # 6. Draw detected hand landmarks
        if results.hand_landmarks:

            for hand_landmarks in results.hand_landmarks:

                # Convert normalized coordinates to pixels
                points = []

                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    points.append((x, y))

                # Draw connections
                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        DOT_COLOR,
                        2
                    )

                # Draw landmark points
                for point in points:
                    cv2.circle(
                        frame,
                        point,
                        5,
                        LINE_COLOR,
                        -1
                    )

        # Display webcam
        cv2.imshow("Hand Landmark Detection", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
