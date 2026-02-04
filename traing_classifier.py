"""
CS 5330, Final Project
Chun-Cheng Liu
Fall 2025

This program will take our database (gesture_data.csv),
and using k-neighbors classifier to traing the model for gesture detection.
It will output a joblib model (knn_model.joblib) as result.
"""

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib # The library for saving and loading models
import os

# --- Configuration ---
DATASET_FILE = 'gesture_data.csv'
MODEL_FILENAME = 'knn_model.joblib'
N_NEIGHBORS = 5 

def train_and_save_model():
    """Loads data, trains kNN, and saves the trained model to disk."""
    
    if not os.path.exists(DATASET_FILE):
        print(f"Error: Training data file '{DATASET_FILE}' not found. Please ensure data is collected.")
        return
        
    print(f"Loading data from {DATASET_FILE}...")
    df = pd.read_csv(DATASET_FILE)
    
    # Separate features (X) from label (y)
    X = df.iloc[:, :-1].values 
    y = df.iloc[:, -1].values
    
    # --- Train the kNN model ---
    print(f"Training kNN Classifier (k={N_NEIGHBORS})...")
    knn = KNeighborsClassifier(n_neighbors=N_NEIGHBORS)
    knn.fit(X, y)
    
    # --- Save the Model ---
    joblib.dump(knn, MODEL_FILENAME)
    
    # --- Evaluation ---
    y_pred = knn.predict(X)
    accuracy = accuracy_score(y, y_pred) * 100
    
    print("-" * 40)
    print(f"Training Complete. Model saved to '{MODEL_FILENAME}'.")
    print(f"Training Accuracy: {accuracy:.2f}%")
    print("-" * 40)

if __name__ == "__main__":
    train_and_save_model()

