# Week 3 Report: FastAPI Predictive Maintenance Service

## 1. Objective

Develop a REST API that accepts industrial machine sensor readings and predicts machine failure using the trained Random Forest model from Week 2.

## 2. Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- Pydantic
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Pytest

## 3. Model Integration

Loaded the trained Random Forest model from:

`models/random_forest.joblib`

The model bundle contains:
- Trained classifier
- Classification threshold: 0.38534246143977635
- Expected feature names and order

## 4. Sensor Input

The API accepts five sensor measurements:

1. Air temperature (K)
2. Process temperature (K)
3. Rotational speed (RPM)
4. Torque (Nm)
5. Tool wear (minutes)

Pydantic validates incoming sensor values.

## 5. Feature Engineering

Two additional features are calculated automatically:

- Temperature difference = Process temperature - Air temperature
- Mechanical power = Torque × 2π × Rotational speed / 60

The API constructs the seven features expected by the trained model in the correct order.

## 6. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Home endpoint |
| GET | `/health` | Model health status |
| POST | `/predict` | Machine failure prediction |

## 7. Prediction Response

The prediction endpoint returns:

- Machine failure classification
- Failure probability
- Prediction status

The classification uses the validation-selected threshold.

## 8. API Documentation

FastAPI Swagger UI is available at:

`http://127.0.0.1:8000/docs`

The OpenAPI documentation includes endpoint descriptions, input validation, request examples, and response schemas.

## 9. Automated Testing

Created automated tests using Pytest and FastAPI TestClient.

Tests performed:

1. Home endpoint test
2. Health endpoint test
3. Valid prediction test
4. Invalid rotational speed test
5. Missing sensor value test

Result: 5 tests passed.

A Starlette deprecation warning related to the HTTP test client dependency was observed. It did not affect test execution.

## 10. Week 3 Conclusion

Successfully developed and tested a FastAPI-based predictive maintenance service integrated with the trained Random Forest classifier.

The service accepts sensor readings, performs feature engineering, predicts machine failure, validates input data, and exposes interactive API documentation.

The API is currently running locally. Production deployment, monitoring, and external industrial data validation remain future tasks.
