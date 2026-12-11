
import cv2
import mediapipe as mp
import pyautogui
import math
import time

# -------------------------------
# INITIALIZATION
# -------------------------------

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

screen_width, screen_height = pyautogui.size()

cap = cv2.VideoCapture(0)

cap.set(3, 640)
cap.set(4, 480)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Cursor smoothing
smoothening = 5

prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

# Click tracking
previous_left = False
previous_right = False

last_click_time = 0
click_cooldown = 0.35

print("AI Virtual Mouse Started!")
print("Press Q to quit.")

# -------------------------------
# MAIN LOOP
# -------------------------------

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Cannot access webcam!")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                landmarks = hand_landmarks.landmark

                # Get important hand points
                index_tip = landmarks[8]
                index_pip = landmarks[6]

                middle_tip = landmarks[12]
                middle_pip = landmarks[10]

                ring_tip = landmarks[16]
                ring_pip = landmarks[14]

                pinky_tip = landmarks[20]
                pinky_pip = landmarks[18]

                thumb_tip = landmarks[4]

                wrist = landmarks[0]
                middle_mcp = landmarks[9]

                # Convert normalized coordinates
                def get_distance(point1, point2):

                    x1 = point1.x * width
                    y1 = point1.y * height

                    x2 = point2.x * width
                    y2 = point2.y * height

                    return math.hypot(
                        x2 - x1, y2 - y1
                    )

                # Check which fingers are raised
                index_up = index_tip.y < index_pip.y
                middle_up = middle_tip.y < middle_pip.y
                ring_up = ring_tip.y < ring_pip.y
                pinky_up = pinky_tip.y < pinky_pip.y

                # Hand-size reference
                hand_scale = get_distance(
                    wrist, middle_mcp
                )

                # Detect pinch gestures
                left_distance = get_distance(
                    thumb_tip, index_tip
                )

                right_distance = get_distance(
                    thumb_tip, middle_tip
                )

                left_pinch = (
                    left_distance < hand_scale * 0.30
                )

                right_pinch = (
                    right_distance < hand_scale * 0.30
                )

                # -------------------------------
                # MOVE CURSOR
                # -------------------------------

                if (
                    index_up
                    and not middle_up
                    and not ring_up
                    and not pinky_up
                    and not left_pinch
                ):

                    target_x = int(
                        index_tip.x * screen_width
                    )

                    target_y = int(
                        index_tip.y * screen_height
                    )

                    # Smooth cursor movement
                    curr_x = prev_x + (
                        target_x - prev_x
                    ) / smoothening

                    curr_y = prev_y + (
                        target_y - prev_y
                    ) / smoothening

                    pyautogui.moveTo(
                        int(curr_x),
                        int(curr_y)
                    )

                    prev_x = curr_x
                    prev_y = curr_y

                    cv2.putText(
                        frame,
                        "MOVING",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                # -------------------------------
                # LEFT AND RIGHT CLICK
                # -------------------------------

                current_time = time.time()

                if (
                    left_pinch
                    and not previous_left
                    and current_time - last_click_time > click_cooldown
                ):

                    pyautogui.click(button="left")

                    last_click_time = current_time

                    cv2.putText(
                        frame,
                        "LEFT CLICK",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 0, 0),
                        2
                    )

                elif (
                    right_pinch
                    and not previous_right
                    and not left_pinch
                    and current_time - last_click_time > click_cooldown
                ):

                    pyautogui.click(button="right")

                    last_click_time = current_time

                    cv2.putText(
                        frame,
                        "RIGHT CLICK",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2
                    )

                # Update click states
                previous_left = left_pinch
                previous_right = right_pinch

                # Draw hand landmarks
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # Display webcam
        cv2.imshow(
            "AI Virtual Mouse",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except pyautogui.FailSafeException:
    print("Emergency stop activated!")

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("AI Virtual Mouse Stopped!")
