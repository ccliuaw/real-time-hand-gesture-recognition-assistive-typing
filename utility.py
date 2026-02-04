"""
CS 5330, Final Project
Chun-Cheng Liu
Fall 2025

This is utility file for the Final Project
We have constants and custom functions here
"""

import numpy as np
import os
import csv
import cv2

# --- Constants ---

CLASS_MAP = {
    '0': 'DIGIT 0', '1': 'DIGIT 1', '2': 'DIGIT 2', '3': 'DIGIT 3', '4': 'DIGIT 4', 
    '5': 'DIGIT 5', '6': 'DIGIT 6', '7': 'DIGIT 7', '8': 'DIGIT 8', '9': 'DIGIT 9',
    's': 'START/STOP', 'e': 'SAVE/ENTER'
}

# --- Feature Normalization Function (Must be identical to training data collection) ---
def normalize_landmarks(hand_landmarks):
    """
    Normalizes hand landmarks to achieve translation and scale invariance.
    (This is the exact logic used to create gesture_data.csv)
    """
    
    # 1. Translation Normalization (Reference to Wrist - Landmark 0)
    wrist_x = hand_landmarks.landmark[0].x
    wrist_y = hand_landmarks.landmark[0].y
    wrist_z = hand_landmarks.landmark[0].z
    
    # 2. Scale Reference (Distance from wrist to index finger base - Landmark 5)
    scale_ref_x = hand_landmarks.landmark[5].x - wrist_x
    scale_ref_y = hand_landmarks.landmark[5].y - wrist_y
    scale_factor = np.sqrt(scale_ref_x**2 + scale_ref_y**2)
    
    if scale_factor < 1e-5:
        scale_factor = 1.0 # Safety check
        
    normalized_features = []
    
    # Flatten and normalize all 21 points
    for landmark in hand_landmarks.landmark:
        rel_x = (landmark.x - wrist_x) / scale_factor
        rel_y = (landmark.y - wrist_y) / scale_factor
        rel_z = (landmark.z - wrist_z) / scale_factor
        
        normalized_features.extend([rel_x, rel_y, rel_z])
        
    return np.array(normalized_features)

# --- write training data to csv file ---
def write_data_to_csv(features, label):
    """Writes the feature vector and label to the CSV file."""
    # Name of the file to save the training data
    DATASET_FILE = 'gesture_data.csv'
    # Flag to ensure the CSV header is only written once
    CSV_HEADER_WRITTEN = True
    
    # Check if the file exists
    if not os.path.exists(DATASET_FILE):
        CSV_HEADER_WRITTEN = False
    
    # Check if the file is empty (without header)
    if os.path.getsize(DATASET_FILE) == 0:
        CSV_HEADER_WRITTEN = False

    with open(DATASET_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        
        # Write header only once
        if not CSV_HEADER_WRITTEN:
            header = [coord for i in range(21) for coord in (f'x{i}', f'y{i}', f'z{i}')]
            header.append('label')
            writer.writerow(header)
            CSV_HEADER_WRITTEN = True
            
        # Create a row: features (63 elements) + label (1 element)
        row = features.tolist()
        row.append(label)
        writer.writerow(row)

# --- draw the progress bar during the detection checking interval
def draw_progress_bar(image, progress_ratio, color=(0, 255, 0)):
    """Draws a progress bar indicating how long the gesture has been held."""
    
    # Calculate bar dimensions
    bar_width = image.shape[1] - 100
    bar_height = 20
    fill_width = int(bar_width * progress_ratio)
    
    # Define rectangle coordinates
    x1, y1 = 50 , int(image.shape[0] * 0.8)
    x2, y2 = 50 + bar_width, y1 + bar_height
    
    # Draw background (empty bar)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
    
    # Draw filled bar
    if fill_width > 0:
        cv2.rectangle(image, (x1, y1), (x1 + fill_width, y2), color, cv2.FILLED)
        
    # Draw percentage text
    cv2.putText(image, f"{int(progress_ratio * 100)}%", (x2 + 10, y2 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
