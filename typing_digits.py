"""
CS 5330, Final Project
Chun-Cheng Liu
Fall 2025

This program can capture user's hand gesture and 
write the digits into a text file (typed_output.txt).

We have 10 gestures for digits from 0 to 9.
A Start gesture to start typing.
A Enter/Save gesture to close the writing and save to text file.
"""

import cv2
import mediapipe as mp
import time
import os
import joblib 
from utility import CLASS_MAP, normalize_landmarks, draw_progress_bar

MODEL_FILENAME = 'knn_model.joblib'
OUTPUT_FILE = 'typed_output.txt'
CONFIRMATION_TIME = 3  # Time in seconds user must hold a gesture (detecting interval)

# --- State Machine Definitions ---
STATE_IDLE = 0
STATE_CONFIRMING_START = 1
STATE_WRITING = 2
STATE_CONFIRMING_DIGIT = 3
STATE_CONFIRMING_ENTER = 4

# --- Global State Variables ---
current_state = STATE_IDLE
confirmation_start_time = None
last_confirmed_gesture = None # Tracks the gesture being held
typing_buffer = []           # Stores digits before saving
output_file_handle = None    # File handle for the writing session

# --- MediaPipe Setup ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- UI Functions ---
def get_status_text(state, gesture_name):
    """Returns the main status text based on the current application state."""
    if state == STATE_IDLE:
        return "IDLE: Start with 'START' gesture."
    elif state == STATE_CONFIRMING_START:
        return f"CONFIRM START: Hold '{gesture_name}'"
    elif state == STATE_WRITING:
        return "WRITING: Enter digits (0-9) or 'SAVE' command."
    elif state == STATE_CONFIRMING_DIGIT:
        return f"CONFIRM DIGIT: Holding '{gesture_name}'"
    elif state == STATE_CONFIRMING_ENTER:
        return f"CONFIRM SAVE: Holding '{gesture_name}'"
    return "UNKNOWN STATE"

# --- State Machine Logic ---
def process_state(predicted_code, current_time, last_frame_prediction):
    """Manages the state transitions and performs file I/O."""
    global current_state, confirmation_start_time, last_confirmed_gesture, output_file_handle

    # Map prediction code to full name for UI
    predicted_name = CLASS_MAP.get(predicted_code, "UNKNOWN")
    
    # --- Check for gesture change (Crucial for resetting timer) ---
    is_same_gesture = (predicted_code == last_frame_prediction)
    
    if not is_same_gesture or current_state == STATE_IDLE or current_state == STATE_WRITING:
        # If gesture changed or we are in a non-confirming state, reset the timer
        confirmation_start_time = current_time
        
    hold_duration = current_time - confirmation_start_time
    
    # --- State Transitions ---

    if current_state == STATE_IDLE:
        if predicted_code == 's': # Start Gesture
            current_state = STATE_CONFIRMING_START
        
    elif current_state == STATE_CONFIRMING_START:
        if predicted_code == 's':
            if hold_duration >= CONFIRMATION_TIME:
                # 1. Action: Create file and switch to writing mode
                output_file_handle = open(OUTPUT_FILE, 'w')
                current_state = STATE_WRITING
                print(f"[{time.strftime('%H:%M:%S')}] Started writing to {OUTPUT_FILE}")
            
        else:
            # Gesture released/changed, go back to idle
            current_state = STATE_IDLE

    elif current_state == STATE_WRITING:
        if predicted_code in [str(i) for i in range(10)]: # Digits 0-9
            current_state = STATE_CONFIRMING_DIGIT
            last_confirmed_gesture = predicted_code # Store the digit code
        elif predicted_code == 'e': # Enter/Save Gesture
            current_state = STATE_CONFIRMING_ENTER
            last_confirmed_gesture = 'e'
        
    elif current_state == STATE_CONFIRMING_DIGIT:
        # Ensure we are holding the same digit that started the confirmation
        if predicted_code == last_confirmed_gesture:
            if hold_duration >= CONFIRMATION_TIME:
                # 1. Action: Type digit to file
                output_file_handle.write(predicted_code)
                output_file_handle.flush() # Ensure it writes immediately
                typing_buffer.append(predicted_code)
                print(f"[{time.strftime('%H:%M:%S')}] Typed: {predicted_code}")
                
                # 2. Transition back to writing
                current_state = STATE_WRITING
                
        else:
            # Gesture released/changed, go back to writing
            current_state = STATE_WRITING
            
    elif current_state == STATE_CONFIRMING_ENTER:
        if predicted_code == 'e':
            if hold_duration >= CONFIRMATION_TIME:
                # 1. Action: Save and close file
                if output_file_handle:
                    output_file_handle.close()
                
                # 2. Reset state variables
                current_state = STATE_IDLE
                typing_buffer.clear()
                print("-" * 30)
                print(f"[{time.strftime('%H:%M:%S')}] Writing finished. File saved.")
                print("-" * 30)
                
        else:
            # Gesture released/changed, go back to writing
            current_state = STATE_WRITING

    # Calculate progress for UI
    if current_state in [STATE_CONFIRMING_START, STATE_CONFIRMING_DIGIT, STATE_CONFIRMING_ENTER]:
        progress = min(1.0, hold_duration / CONFIRMATION_TIME)
    else:
        progress = 0.0
        
    return predicted_name, progress

# --- Main Application Loop ---
def main():
    # Load the trained classifier
    if not os.path.exists(MODEL_FILENAME):
        print(f"Error: Model file '{MODEL_FILENAME}' not found. Run train_classifier.py first.")
        return

    print(f"Loading trained classifier from {MODEL_FILENAME}...")
    knn_model = joblib.load(MODEL_FILENAME)
    
    # Initialize state variables that can't be global
    last_frame_prediction = None
    
    cap = cv2.VideoCapture(0)
    
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, 
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

        while cap.isOpened():
            current_time = time.time()
            success, image = cap.read()
            if not success: break
            
            # MediaPipe processing
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = hands.process(image_rgb)
            image.flags.writeable = True
            
            current_prediction_code = None
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    
                    # 1. Normalize landmarks
                    live_features = normalize_landmarks(hand_landmarks)
                    
                    # 2. Predict the gesture
                    prediction_code = knn_model.predict([live_features])[0]
                    current_prediction_code = prediction_code # Store for state processing
                    
                    # Draw landmarks
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # --- State Machine Update ---
            if current_prediction_code is None:
                # If no hand is detected, treat it as an empty/unknown prediction
                current_prediction_code = "None" 
                
            predicted_name, progress = process_state(current_prediction_code, current_time, last_frame_prediction)
            
            # --- UI Display ---
            status_text = get_status_text(current_state, predicted_name)
            
            # Draw Progress Bar
            draw_progress_bar(image, progress)
            
            # Draw Status Text
            cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 225, 0), 2, cv2.LINE_AA)
            
            # Display the contents of the file buffer at down-left corner
            buffer_text = "".join(typing_buffer)
            cv2.putText(image, f"BUFFER: {buffer_text}", (10, image.shape[0] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2, cv2.LINE_AA)
            
            # Store prediction code for next frame comparison
            last_frame_prediction = current_prediction_code
            
            cv2.imshow('Assistive Typing Detector', image)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    # Final cleanup (in case of force quit)
    if output_file_handle and not output_file_handle.closed:
        output_file_handle.close()
        print("Application closed. Unsaved file was closed.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

