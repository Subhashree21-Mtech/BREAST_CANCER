
from pathlib import Path
import sys

# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python's import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests
import streamlit as st

from src.predictor import FEATURE_NAMES


# -----------------------------------
# 1. Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Breast Cancer Detection System",
    page_icon="🎗️",
    layout="wide"
)


# -----------------------------------
# 2. Load example dataset values
# -----------------------------------

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "breast_cancer.csv"

if DATA_PATH.exists():
    sample_df = pd.read_csv(DATA_PATH)
    sample_defaults = (
        sample_df.drop(columns=["target"], errors="ignore")
        .iloc[0]
        .to_dict()
    )
else:
    sample_defaults = {}


# -----------------------------------
# 3. Application heading
# -----------------------------------

st.title("🎗️ Breast Cancer Detection System")

st.write(
    "An educational machine-learning application "
    "using Support Vector Machine (SVM)."
)

st.info(
    "This application is an academic prototype. "
    "It is not clinically validated and must not be used "
    "for medical diagnosis or treatment decisions."
)

st.divider()


# -----------------------------------
# 4. Input form
# -----------------------------------

st.header("Enter Tumor Measurements")

st.caption(
    "The fields are prefilled with one example record from "
    "the demonstration dataset. You can change the values."
)

feature_groups = {
    "Mean Measurements": [
        f for f in FEATURE_NAMES if f.startswith("mean ")
    ],
    "Standard Error Measurements": [
        f for f in FEATURE_NAMES if f.endswith("error")
    ],
    "Worst Measurements": [
        f for f in FEATURE_NAMES if f.startswith("worst ")
    ]
}

measurements = {}

with st.form("prediction_form"):

    for group_name, features in feature_groups.items():

        st.subheader(group_name)

        columns = st.columns(2)

        for index, feature in enumerate(features):

            default_value = float(sample_defaults.get(feature, 0.0))

            with columns[index % 2]:

                measurements[feature] = st.number_input(
                    label=feature.title(),
                    value=default_value,
                    format="%.6f",
                    key=f"input_{feature}"
                )

    submitted = st.form_submit_button(
        "Predict Diagnosis",
        use_container_width=True
    )


# -----------------------------------
# 5. Send data to FastAPI
# -----------------------------------

if submitted:

    api_url = "http://127.0.0.1:8000/predict"

    payload = {
        "measurements": measurements
    }

    try:

        with st.spinner("Processing prediction..."):

            response = requests.post(
                api_url,
                json=payload,
                timeout=15
            )

            response.raise_for_status()

            result = response.json()

        st.divider()
        st.header("Prediction Result")

        diagnosis = result["result"]["diagnosis"]
        prediction = result["result"]["prediction"]

        st.write(f"**Model output: {diagnosis}**")

        st.write(f"Encoded prediction: {prediction}")

        st.success("Prediction request completed successfully.")

        st.warning(
            "This is an experimental model output, not a medical "
            "diagnosis. Please consult a qualified healthcare "
            "professional for medical assessment."
        )

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to the FastAPI backend. "
            "Please make sure the backend is running."
        )

    except requests.exceptions.Timeout:

        st.error("The API request timed out. Please try again.")

    except requests.exceptions.HTTPError:

        try:
            error_details = response.json()
        except ValueError:
            error_details = response.text

        st.error(f"API error: {error_details}")

    except Exception as error:

        st.error(f"Unexpected error: {error}")
