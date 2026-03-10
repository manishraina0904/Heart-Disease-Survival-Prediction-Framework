"""
predict_heart_disease.py

Standalone script to load a trained heart disease prediction model and perform predictions
on either a single patient (hardcoded example) or a batch of patients from a CSV file.

Usage:
- Uncomment the desired mode (single patient or batch) at the bottom of the script.
- Ensure 'best_heart_disease_model_inference.pkl' is in the same directory.
- For batch mode, ensure 'new_patients.csv' is present with correct columns.

Author: Expert Python Engineer
"""

import os
import sys
import joblib
import pandas as pd

# Required columns in the specified order
REQUIRED_COLUMNS = [
    'age','anaemia','creatinine_phosphokinase','diabetes','ejection_fraction',
    'high_blood_pressure','platelets','serum_creatinine','serum_sodium','sex',
    'smoking','time'
]

# Hardcoded single patient data example (for demo purposes)
single_patient_data = {
    'age': 60,
    'anaemia': 0,
    'creatinine_phosphokinase': 230,
    'diabetes': 0,
    'ejection_fraction': 38,
    'high_blood_pressure': 1,
    'platelets': 263358.03,
    'serum_creatinine': 1.1,
    'serum_sodium': 136,
    'sex': 1,
    'smoking': 0,
    'time': 4
}

def check_columns(df_columns):
    """
    Check if the dataframe columns match the required columns exactly in order.
    """
    if list(df_columns) != REQUIRED_COLUMNS:
        missing = [col for col in REQUIRED_COLUMNS if col not in df_columns]
        extra = [col for col in df_columns if col not in REQUIRED_COLUMNS]
        print("Error: Columns in the data do not match the required columns.")
        if missing:
            print(f"  Missing columns: {missing}")
        if extra:
            print(f"  Unexpected extra columns: {extra}")
        print(f"  Required columns (in order): {REQUIRED_COLUMNS}")
        print(f"  Provided columns: {list(df_columns)}")
        return False
    return True

def load_model(model_path='best_heart_disease_model_inference.pkl'):
    """
    Load the trained model from the specified path.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found in the current directory.")
        sys.exit(1)
    try:
        model = joblib.load(model_path)
        print(f"Model loaded successfully from '{model_path}'.")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

def predict_single_patient(model, patient_dict):
    """
    Predict label and probability for a single patient dictionary.
    """
    print("\nSingle Patient Prediction Mode")
    print("-" * 30)
    # Convert dict to DataFrame with one row
    df = pd.DataFrame([patient_dict])
    if not check_columns(df.columns):
        sys.exit(1)
    try:
        pred_label = model.predict(df)[0]
        pred_prob = model.predict_proba(df)[0][1]  # Probability of class 1 (Disease)
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)
    print("Patient Details:")
    for key, value in patient_dict.items():
        print(f"  {key}: {value}")
    print(f"\nPredicted Label: {pred_label} ({'Disease' if pred_label == 1 else 'No Disease'})")
    print(f"Predicted Probability of Heart Disease: {pred_prob:.4f}")

def predict_batch(model, csv_path='new_patients.csv', output_path='predictions.csv'):
    """
    Predict labels and probabilities for a batch of patients from a CSV file.
    Writes results to a new CSV file with added columns.
    """
    print("\nBatch Prediction Mode")
    print("-" * 30)
    if not os.path.exists(csv_path):
        print(f"Error: CSV file '{csv_path}' not found in the current directory.")
        sys.exit(1)
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV file '{csv_path}': {e}")
        sys.exit(1)
    if not check_columns(df.columns):
        sys.exit(1)
    try:
        pred_labels = model.predict(df)
        pred_probs = model.predict_proba(df)[:, 1]  # Probability of class 1 (Disease)
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)
    df['Predicted_Label'] = pred_labels
    df['Predicted_Probability'] = pred_probs
    try:
        df.to_csv(output_path, index=False)
        print(f"Predictions saved successfully to '{output_path}'.")
    except Exception as e:
        print(f"Error saving predictions to CSV: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Load the model
    model = load_model()

    # Example usage:
    # Uncomment one of the following blocks to run the desired mode.

    # --- Single patient prediction example ---
    predict_single_patient(model, single_patient_data)

    # --- Batch prediction example ---
    # predict_batch(model, csv_path='new_patients.csv', output_path='predictions.csv')
