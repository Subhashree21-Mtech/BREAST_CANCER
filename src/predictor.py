
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# 1. Define the 30 input features in the original dataset order
FEATURE_NAMES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension"
]


# 2. Locate and load the final Logistic Regression pipeline
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "logistic_regression_final.pkl"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


# 3. Create a reusable prediction function
def predict_diagnosis(input_data: dict) -> dict:

    if not isinstance(input_data, dict):
        raise TypeError("Input must be a dictionary.")

    missing_features = [
        feature for feature in FEATURE_NAMES
        if feature not in input_data
    ]

    extra_features = [
        feature for feature in input_data
        if feature not in FEATURE_NAMES
    ]

    if missing_features or extra_features:
        raise ValueError(
            f"Missing features: {missing_features}. "
            f"Unexpected features: {extra_features}."
        )

    try:
        values = {
            feature: float(input_data[feature])
            for feature in FEATURE_NAMES
        }
    except (TypeError, ValueError):
        raise ValueError("All feature values must be numeric.")

    if not np.isfinite(list(values.values())).all():
        raise ValueError("Feature values must be finite numbers.")

    # Preserve the exact feature order
    input_df = pd.DataFrame(
        [values],
        columns=FEATURE_NAMES
    )

    prediction = int(model.predict(input_df)[0])

    if prediction == 0:
        diagnosis = "Malignant"
    else:
        diagnosis = "Benign"

    return {
        "prediction": prediction,
        "diagnosis": diagnosis
    }
