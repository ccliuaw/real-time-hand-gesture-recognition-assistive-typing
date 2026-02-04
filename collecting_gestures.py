"""
CS 5330, Final Project
Chun-Cheng Liu
Fall 2025

This program if for detecting hand gesture,
and collecting gesture data (feature vectors).

Start the program and it will show if we detect a gesture or not.
After a gesture has been detected, by pressing 't', we can type a label in the terminal.
It will collect the featrue vector and append it into gesture_data.csv (which is our database).
By pressing 'q', we can quit the program.

We have 12 gestures for this project [0~9, 's', 'e'],
0~9 are for digits, 's' is for Start, 'e' is for Enter/Save.
"""

import cv2
import mediapipe as mp
import time
from utility import normalize_landmarks, write_data_to_csv

# 1. Initialize MediaPipe Hands solution
# mp_drawing is used to draw the landmarks on the image
mp_drawing = mp.solutions.drawing_utils
# mp_hands is the main module for the hand landmarker
mp_hands = mp.solutions.hands

# 2. Initialize Video Capture
cap = cv2.VideoCapture(0) # 0 is typically the default webcam

# Set up the Hand Landmarker model
with mp_hands.Hands(
    static_image_mode=False, # Set to False for video/real-time processing
    max_num_hands=1,         # We only need to track one hand for digit input
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:
    
    print("MediaPipe Hands Detector initialized. Press 'q' to quit.")
    print("pressing 't' for saving training data")

    while cap.isOpened():
        key = cv2.waitKey(5) & 0xFF # user pressing key for interaction

        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # 3. Process Image
        
        # Convert the BGR image to RGB (MediaPipe prefers RGB)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Set image to read-only (improves performance)
        image.flags.writeable = False
        
        # Process the image to find hands and generate landmarks
        results = hands.process(image)

        # 4. Draw Landmarks and Annotations
        
        # Convert the image back to BGR for display in OpenCV
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw all 21 landmarks and the connections on the hand
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2))
                
                # Optional: Add text indicating hand presence
                cv2.putText(image, "Hand Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                            1, (0, 255, 0), 2, cv2.LINE_AA)
                
                # pressing 't' for saving training data
                if key == ord('t'):
                    features = normalize_landmarks(hand_landmarks)
                    print("\n--- Training Mode ---")
                    print("Enter Label (0-9, s=Start, e=Save/Enter): ", end='', flush=True)
                    
                    # Use input() to pause the stream and get the user's label
                    try:
                        label = input()
                        if label.lower() in [str(i) for i in range(10)] + ['s', 'e']:
                            write_data_to_csv(features, label)
                            print(f"SUCCESS: Captured 1 sample for label '{label}'.")
                        else:
                            print("Invalid label. Sample discarded.")
                    except EOFError:
                        print("Input aborted.")
                    
                    print("---------------------\n")

                # pressing 'p' for take a screenshot
                if key == ord('p'):
                    screenshot_filename = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(screenshot_filename, image)
                    print(f"\n[SCREENSHOT] Saved current frame to {screenshot_filename}")


        # 5. Display
        cv2.imshow('MediaPipe Hand Detector', image)
        
        # Exit loop on 'q'
        if key == ord('q'):
            break

# 6. Cleanup
cap.release()
cv2.destroyAllWindows()

