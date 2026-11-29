
from fastapi import FastAPI

from src.api.schemas import SensorInput, PredictionResponse
from src.api.prediction_service import (
    predict_machine_failure,
    model,
)

app = FastAPI(
    title="Industrial Predictive Maintenance API",
    description="""
    ## Predictive Maintenance System

    Machine failure prediction using a trained Random Forest model.

    ### Features
    - Sensor input validation
    - Automated feature engineering
    - Machine failure probability prediction
    - Model health monitoring

    ### Input Sensors
    - Air temperature (K)
    - Process temperature (K)
    - Rotational speed (RPM)
    - Torque (Nm)
    - Tool wear (minutes)
    """,
    version="1.0.0",
    contact={
        "name": "Predictive Maintenance Project",
    },
)


@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance API is running",
        "status": "healthy",
    }

@app.get("/health")
def health_check():

    if model is None:
        return {
            "status": "unhealthy",
            "model": "not loaded",
        }

    return {
        "status": "healthy",
        "model": "Random Forest",
        "model_loaded": True,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(sensor_data: SensorInput):
    result = predict_machine_failure(sensor_data)

    return {
        "success": True,
        "prediction": result,
    }
