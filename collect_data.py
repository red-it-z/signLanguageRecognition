import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import re
import time
import math
from datetime import datetime

# -----------------------------
# SETTINGS
# -----------------------------

RECORDINGS_PER_SAMPLE = 30
COUNTDOWN = 3
RECORDER = input("Enter your name: ").strip() or "Unknown"

LABELS = {
    ord("1"): "Hello",
    ord("2"): "Yes",
    ord("3"): "No",
    ord("4"): "Thank_You",
    ord("5"): "Help",
    ord("6"): "Bye"
}

DATASET_FOLDER = "dataset"

# Purple lines and pink dots (OpenCV uses BGR)
LINE_COLOR = (128, 0, 128)
DOT_COLOR = (180, 105, 255)

# Hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Pose skeleton connections
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)
]

# -----------------------------
# LOAD MEDIAPIPE MODELS
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

hand_options = Vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=Vision.RunningMode.VIDEO,
    num_hands=2
)

pose_options = Vision.PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=Vision.RunningMode.VIDEO
)

# -----------------------------
# DRAWING FUNCTIONS
# -----------------------------

def get_pixel_coordinates(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))

    return x, y


def draw_landmarks(frame, landmarks, connections):
    height, width = frame.shape[:2]

    # Draw connecting lines
    for start, end in connections:
        x1, y1 = get_pixel_coordinates(
            landmarks[start], width, height
        )
        x2, y2 = get_pixel_coordinates(
            landmarks[end], width, height
        )

        cv2.line(
            frame, (x1, y1), (x2, y2),
            LINE_COLOR, 2
        )

    # Draw pink dots
    for landmark in landmarks:
        x, y = get_pixel_coordinates(
            landmark, width, height
        )

        cv2.circle(
            frame, (x, y), 4,
            DOT_COLOR, -1
        )


# -----------------------------
# SAVE SAMPLE
# -----------------------------

def save_sample(label, pose_frames, hand_frames):
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", RECORDER)

    folder = os.path.join(DATASET_FOLDER, label)
    os.makedirs(folder, exist_ok=True)

    existing = [
        file for file in os.listdir(folder)
        if file.startswith(safe_name + "_")
        and file.endswith(".npz")
    ]

    sample_number = len(existing) + 1

    filename = f"{safe_name}_{sample_number:03d}.npz"
    filepath = os.path.join(folder, filename)

    timestamp = datetime.now().isoformat(timespec="seconds")

    np.savez_compressed(
        filepath,
        pose=np.array(pose_frames, dtype=np.float32),
        hands=np.array(hand_frames, dtype=np.float32),
        label=np.array(label),
        recorder=np.array(RECORDER),
        timestamp=np.array(timestamp)
    )

    # Keep a record of who collected each sample
    manifest_path = os.path.join(DATASET_FOLDER, "manifest.csv")

    file_exists = os.path.isfile(manifest_path)

    with open(manifest_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "filename", "label", "recorder",
                "frames", "timestamp"
            ])

        writer.writerow([
            filename, label, RECORDER,
            RECORDINGS_PER_SAMPLE, timestamp
        ])

    print(f"\nSaved: {filepath}")


# -----------------------------
# MAIN PROGRAM
# -----------------------------

selected_label = "Hello"

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not open webcam.")
    exit()

print("\nDATA COLLECTION STARTED")
print("1 = Hello | 2 = Yes | 3 = No")
print("4 = Thank You | 5 = Help | 6 = Bye")
print("SPACE = Record | Q = Quit\n")

with Vision.HandLandmarker.create_from_options(hand_options) as hand_detector:

    with Vision.PoseLandmarker.create_from_options(pose_options) as pose_detector:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            # Mirror webcam image
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # Convert image to RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            hand_results = hand_detector.detect_for_video(
                mp_image, timestamp_ms
            )

            pose_results = pose_detector.detect_for_video(
                mp_image, timestamp_ms
            )

            # Draw hands
            if hand_results.hand_landmarks:
                for hand in hand_results.hand_landmarks:
                    draw_landmarks(
                        frame, hand, HAND_CONNECTIONS
                    )

            # Draw pose
            if pose_results.pose_landmarks:
                for pose in pose_results.pose_landmarks:
                    draw_landmarks(
                        frame, pose, POSE_CONNECTIONS
                    )

            # Display selected word
            cv2.putText(
                frame,
                f"Selected sign: {selected_label}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, DOT_COLOR, 2
            )

            cv2.putText(
                frame,
                "1-6: Select sign | SPACE: Record | Q: Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, LINE_COLOR, 2
            )

            cv2.imshow("Sign Language Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            # Select a label
            if key in LABELS:
                selected_label = LABELS[key]
                print(f"Selected: {selected_label}")

            # Start recording
            elif key == ord(" "):

                print(f"\nRecording {selected_label}...")

                start_time = time.time()

                while (time.time() - start_time) < COUNTDOWN:

                    success, frame = camera.read()

                    if not success:
                        print("Camera error. Sample cancelled.")
                        break

                    frame = cv2.flip(frame, 1)

                    elapsed = time.time() - start_time
                    seconds_left = math.ceil(COUNTDOWN - elapsed)

                    cv2.putText(
                        frame,
                        f"Recording: {seconds_left}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, DOT_COLOR, 3    
                    )                    

                    cv2.imshow(
                        "Sign Language Data Collection", frame
                    )
                    
                    cv2.waitKey(1)


                pose_frames = []
                hand_frames = []

                for frame_number in range(RECORDINGS_PER_SAMPLE):

                    success, frame = camera.read()

                    if not success:
                        print("Camera error. Sample cancelled.")
                        break

                    frame = cv2.flip(frame, 1)

                    height, width = frame.shape[:2]

                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )
                    rgb = np.ascontiguousarray(rgb)

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp_ms = time.monotonic_ns() // 1_000_000

                    hand_results = hand_detector.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    pose_results = pose_detector.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    # Default values are NaN when a landmark is missing
                    # Pose: 33 landmarks, each with x, y, z,
                    # visibility and presence
                    pose_data = np.full((33, 5), np.nan, dtype=np.float32)

                    if pose_results.pose_landmarks:
                        pose = pose_results.pose_landmarks[0]

                        pose_data = np.array([
                            [
                                lm.x, lm.y, lm.z,
                                lm.visibility if lm.visibility is not None else np.nan,
                                lm.presence if lm.presence is not None else np.nan
                            ]
                            for lm in pose
                        ], dtype=np.float32)

                    # Hands: 2 hands, 21 landmarks,
                    # each with x, y, z
                    hands_data = np.full(
                        (2, 21, 3), np.nan, dtype=np.float32
                    )

                    if hand_results.hand_landmarks:
                        for i, hand in enumerate(hand_results.hand_landmarks):

                            # Use detected handedness to assign left/right
                            side = i

                            if hand_results.handedness and i < len(hand_results.handedness):
                                category = hand_results.handedness[i][0].category_name
                                side = 0 if category == "Left" else 1

                            hands_data[side] = np.array([
                                [lm.x, lm.y, lm.z]
                                for lm in hand
                            ], dtype=np.float32)

                    pose_frames.append(pose_data)
                    hand_frames.append(hands_data)

                    # Show progress
                    display = frame.copy()

                    cv2.putText(
                        display,
                        f"Recording: {frame_number + 1}/{RECORDINGS_PER_SAMPLE}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, DOT_COLOR, 2
                    )

                    cv2.imshow(
                        "Sign Language Data Collection", display
                    )

                    cv2.waitKey(1)

                if len(pose_frames) == RECORDINGS_PER_SAMPLE:
                    save_sample(
                        selected_label,
                        pose_frames,
                        hand_frames
                    )
                else:
                    print("Sample was not saved.")

            elif key == ord("q"):
                break

camera.release()
cv2.destroyAllWindows()

print("\nData collection finished.")
