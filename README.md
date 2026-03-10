# Heart Disease Prediction Script

This project contains a standalone Python script `predict_heart_disease.py` that loads a pre-trained heart disease prediction model and performs predictions on new patient data.

## Features

- Load a trained model (`best_heart_disease_model_inference.pkl`) using `joblib`.
- Predict heart disease for a single patient (hardcoded example) or a batch of patients from a CSV file.
- Validate input data columns for correctness and order.
- Output predictions with labels and probabilities.
- Save batch predictions to a CSV file (`predictions.csv`).
- Clear user-friendly messages and error handling.

## Requirements

- Python 3.7 or higher
- Packages listed in `requirements.txt`

## Setup

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the following files are in the same directory as the script:

- `predict_heart_disease.py`
- `best_heart_disease_model_inference.pkl`
- (Optional) `new_patients.csv` for batch predictions

## Usage

Edit `predict_heart_disease.py` to uncomment the desired mode:

- Single patient prediction (default example included)
- Batch prediction from CSV file

Run the script:

```bash
python predict_heart_disease.py
```

## Notes

- The script checks for required columns and their order.
- Errors are handled gracefully with helpful messages.
- Modify the hardcoded single patient data or CSV file path as needed.

## License

This project is provided as-is without warranty.
