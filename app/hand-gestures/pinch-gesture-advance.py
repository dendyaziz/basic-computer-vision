import cv2
import mediapipe as mp
import math

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Adjustable thresholds (tune these based on your testing)
PINCH_THRESHOLD_MIN = 0.22  # Distance when fingers are touching (as ratio of palm width)
PINCH_THRESHOLD_MAX = 1.1  # Distance when fingers are fully open (as ratio of palm width)
calibration_mode = False

while True:
    success, frame = cap.read()
    if success:
        RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(RGB_frame)

        if result.multi_hand_landmarks:
            handLandmarks = result.multi_hand_landmarks[0]

            # Get thumb and index fingertips
            thumbTip = handLandmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            indexTip = handLandmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

            # Calculate palm width as reference (wrist to middle finger MCP)
            wrist = handLandmarks.landmark[mp_hands.HandLandmark.WRIST]
            middleMCP = handLandmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
            palmWidth = math.sqrt((wrist.x - middleMCP.x) ** 2 + (wrist.y - middleMCP.y) ** 2)

            # Calculate raw distance between thumb and index
            rawDistance = math.sqrt((thumbTip.x - indexTip.x) ** 2 + (thumbTip.y - indexTip.y) ** 2)

            # Normalize distance relative to palm width
            normalizedDistance = rawDistance / palmWidth if palmWidth > 0 else 0

            # Map to 0-1 range using thresholds
            pinchValue = (normalizedDistance - PINCH_THRESHOLD_MIN) / (PINCH_THRESHOLD_MAX - PINCH_THRESHOLD_MIN)
            pinchValue = max(0.0, min(1.0, pinchValue))  # Clamp between 0 and 1

            print(f"Raw: {rawDistance:.4f} | Normalized: {normalizedDistance:.4f} | Pinch: {pinchValue:.4f}")

            # Visual feedback
            color = (0, 255, 0) if pinchValue < 0.3 else (0, 165, 255) if pinchValue < 0.7 else (0, 0, 255)
            cv2.putText(frame, f"Pinch: {pinchValue:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # Show calibration status
            if calibration_mode:
                cv2.putText(frame, "CALIBRATION MODE", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"MIN: {PINCH_THRESHOLD_MIN:.3f} MAX: {PINCH_THRESHOLD_MAX:.3f}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.imshow('capture image', frame)

        # Keyboard controls
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('c'):
            calibration_mode = not calibration_mode
            print(f"Calibration mode: {'ON' if calibration_mode else 'OFF'}")
        elif key == ord('m') and calibration_mode and result.multi_hand_landmarks:
            PINCH_THRESHOLD_MIN = normalizedDistance
            print(f"MIN set to: {PINCH_THRESHOLD_MIN:.4f}")
        elif key == ord('x') and calibration_mode and result.multi_hand_landmarks:
            PINCH_THRESHOLD_MAX = normalizedDistance
            print(f"MAX set to: {PINCH_THRESHOLD_MAX:.4f}")

cv2.destroyAllWindows()
