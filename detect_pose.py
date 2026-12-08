
import cv2
import mediapipe as mp
import numpy as np
import time

# 1. Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# 2. Define pose connections
POSE_CONNECTIONS = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

# 3. Configure the model
options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

# 4. Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

# 5. Create pose landmarker
with PoseLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Failed to capture frame")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        # Timestamp in milliseconds
        timestamp = time.monotonic_ns() // 1_000_000

        # Detect pose
        results = landmarker.detect_for_video(
            mp_image, timestamp
        )

        # 6. Draw landmarks
        if results.pose_landmarks:

            landmarks = results.pose_landmarks[0]

            # Draw connections
            for connection in POSE_CONNECTIONS:
                start = connection.start
                end = connection.end

                x1 = int(landmarks[start].x * width)
                y1 = int(landmarks[start].y * height)

                x2 = int(landmarks[end].x * width)
                y2 = int(landmarks[end].y * height)

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (128, 0, 128),
                    2
                )

            # Draw landmark points
            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (180, 105, 255),
                    -1
                )

        # Display webcam
        cv2.imshow("Pose Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
