
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Annotated

from src.predictor import predict_diagnosis, FEATURE_NAMES


# Create FastAPI application
app = FastAPI(
    title="Breast Cancer Detection API",
    description="Educational machine-learning prediction API",
    version="1.0.0"
)


# Define request format
class BreastCancerInput(BaseModel):

    measurements: dict[str, Annotated[float, Field(allow_inf_nan=False)]]


# Home route
@app.get("/")
def home():
    return {
        "message": "Breast Cancer Detection API is running!",
        "status": "success"
    }


# Health check route
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "SVM"
    }


# Prediction route
@app.post("/predict")
def predict(data: BreastCancerInput):

    try:
        result = predict_diagnosis(data.measurements)

        return {
            "status": "success",
            "result": result,
            "disclaimer": (
                "Educational prototype only. "
                "Not intended for clinical diagnosis."
            )
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )
