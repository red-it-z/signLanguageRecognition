
import cv2

# Open the default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:

    # Capture a frame
    success, frame = cap.read()

    if not success:
        print("Failed to capture frame")
        break

    # Mirror the image
    frame = cv2.flip(frame, 1)

    # Display the webcam
    cv2.imshow("My First Webcam", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
