import cv2
import mediapipe as mp
import pyautogui
import math

# Initialize video capture
video = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not video.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initialize MediaPipe Hands
handGesture = mp.solutions.hands.Hands()
drawingTools = mp.solutions.drawing_utils
screenWidth, screenHeight = pyautogui.size()

# Variables to track finger gesture
click_threshold = 40  # Distance threshold for clicking

while True:
    ret, frame = video.read()
    
    # Check if the frame was captured successfully
    if not ret:
        print("Error: Could not read frame.")
        break

    frame = cv2.flip(frame, 1)
    frameHeight, frameWidth, _ = frame.shape
    rgbConvertedFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = handGesture.process(rgbConvertedFrame)
    
    # Check if hands are detected
    if output.multi_hand_landmarks:
        for hand in output.multi_hand_landmarks:
            drawingTools.draw_landmarks(frame, hand)
            landmarks = hand.landmark
            
            # Get the index finger tip and middle finger tip positions
            index_finger_tip = landmarks[8]  # Index finger tip
            middle_finger_tip = landmarks[12]  # Middle finger tip
            
            # Calculate the position of the index finger and middle finger
            x_index = int(index_finger_tip.x * frameWidth)
            y_index = int(index_finger_tip.y * frameHeight)
            x_middle = int(middle_finger_tip.x * frameWidth)
            y_middle = int(middle_finger_tip.y * frameHeight)

            # Move the mouse cursor
            mousePositionX = screenWidth / frameWidth * x_index
            mousePositionY = screenHeight / frameHeight * y_index
            pyautogui.moveTo(mousePositionX, mousePositionY)

            # Calculate the distance between the index finger and middle finger
            distance = math.sqrt((x_index - x_middle) ** 2 + (y_index - y_middle) ** 2)

            # Perform a left click if the fingers are close enough
            if distance < click_threshold:
                pyautogui.click()

    cv2.imshow('Virtual Mouse', frame)
    
    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
video.release()
cv2.destroyAllWindows()
