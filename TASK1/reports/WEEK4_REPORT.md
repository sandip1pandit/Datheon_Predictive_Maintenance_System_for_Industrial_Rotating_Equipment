# Week 4 Report — Deployment and Production Integration

## 1. Overview

Week 4 focused on deploying the AI-Powered Predictive Maintenance System for Industrial Rotating Equipment.

The trained Random Forest model was integrated with a FastAPI backend and Streamlit dashboard. The application was containerized using Docker and Docker Compose, tested locally, and deployed to cloud platforms.

## 2. Docker Containerization

Docker was used to package the application and its dependencies into containers.

### Docker components

- `Dockerfile` — builds the FastAPI backend image.
- `Dockerfile.dashboard` — builds the Streamlit dashboard image.
- `docker-compose.yml` — manages both application services.

### Local services

| Service | Port | Purpose |
|---|---:|---|
| FastAPI | 8000 | Machine failure prediction API |
| Streamlit | 8501 | Interactive prediction dashboard |

Both services were successfully started and verified using Docker Compose.

### Verification

- FastAPI health endpoint returned a healthy status.
- Streamlit health endpoint returned `ok`.
- Dashboard successfully communicated with the FastAPI container.
- Prediction requests were processed successfully.

## 3. GitHub Actions — Continuous Integration

A GitHub Actions workflow was configured to automate project validation.

Workflow file:

`.github/workflows/ci.yml`

The pipeline performs:

1. Repository checkout.
2. Python 3.12 setup.
3. Dependency installation.
4. Python syntax validation.
5. Automated API testing using Pytest.

### Test results

| Check | Result |
|---|---|
| Python syntax validation | Passed |
| API tests | 5 passed |
| GitHub Actions workflow | Successful |

The workflow runs automatically on pushes and pull requests targeting the `main` branch.

## 4. Cloud Deployment

### FastAPI Backend — Render

The FastAPI application was deployed using Render with Docker runtime.

Deployment configuration:

| Setting | Value |
|---|---|
| Platform | Render |
| Runtime | Docker |
| Root directory | `TASK1` |
| Region | Singapore |
| Instance | Free |
| Health check | `/health` |

Live API:

https://predictive-maintenance-api-7dee.onrender.com

Swagger documentation:

https://predictive-maintenance-api-7dee.onrender.com/docs

Health endpoint:

https://predictive-maintenance-api-7dee.onrender.com/health

The deployed health endpoint returned:

```json
{
  "status": "healthy",
  "model": "Random Forest",
  "model_loaded": true
}
```

### Streamlit Dashboard — Streamlit Community Cloud

The interactive dashboard was deployed using Streamlit Community Cloud.

Deployment configuration:

| Setting | Value |
|---|---|
| Platform | Streamlit Community Cloud |
| Repository | GitHub |
| Branch | `main` |
| Main file | `TASK1/dashboard/app.py` |
| Python version | 3.12 |

The dashboard connects to the deployed Render API through the `PREDICTION_API_URL` Streamlit secret.

Live dashboard:

https://real-predictive-maintenance-dashboard.streamlit.app/

## 5. Live Application Testing

The deployed API was tested using HTTP requests.

### Health check

The `/health` endpoint successfully confirmed that the Random Forest model was loaded.

### Prediction test

A sample sensor request was submitted:

```json
{
  "air_temperature": 300,
  "process_temperature": 310,
  "rotational_speed": 1500,
  "torque": 40,
  "tool_wear": 100
}
```

The API returned a successful response with a Normal classification.

### Dashboard testing

The live dashboard was tested with different sensor inputs.

Three prediction scenarios were captured:

- Normal
- Elevated Risk
- Failure Risk

The dashboard displayed the model prediction, estimated failure probability, and corresponding alert.

## 6. Project Screenshots

### Docker and API documentation

See the Swagger API screenshot:

`TASK1/screenshots/api-swagger.png`

### Dashboard prediction scenarios

- Normal: `TASK1/screenshots/dashboard-normal.png`
- Elevated Risk: `TASK1/screenshots/dashboard-elevated-risk.png`
- Failure Risk: `TASK1/screenshots/dashboard-failure-risk.png`

### CI pipeline

GitHub Actions successful workflow:

`TASK1/screenshots/github-actions-success.png`

## 7. Deployment Architecture

The completed application follows this architecture:

```text
             User
              |
              v
     Streamlit Dashboard
     (Community Cloud)
              |
              v
        HTTPS Request
              |
              v
       FastAPI Backend
           (Render)
              |
              v
       Prediction Service
              |
              v
       Random Forest Model
              |
              v
      Prediction Response
              |
              v
     Dashboard Visualization
```

Docker and Docker Compose support local containerized execution, while GitHub Actions automates code validation and testing.

## 8. Deployment Limitations

- The Render free instance may sleep after inactivity, causing delays on the first request.
- The AI4I 2020 dataset is synthetic.
- The current model performs tabular classification rather than chronological time-series forecasting.
- The dashboard's health indicator is an interpretation of model-estimated failure probability, not a certified equipment health measurement.
- The application is not connected to physical industrial sensors.

## 9. Week 4 Outcome

The following deployment objectives were completed:

- FastAPI backend containerized.
- Streamlit dashboard containerized.
- Docker Compose configuration verified.
- GitHub Actions CI pipeline implemented.
- API deployed successfully on Render.
- Dashboard deployed successfully on Streamlit Community Cloud.
- Live API health and prediction requests tested.
- Dashboard prediction scenarios captured.

**Week 4 Status: Completed**

## 10. Final Project Outcome

The project now demonstrates an end-to-end machine learning workflow, covering:

- Data ingestion and exploratory analysis.
- Feature engineering and model development.
- Supervised machine failure classification.
- Anomaly detection experimentation.
- REST API development.
- Interactive dashboard development.
- Docker containerization.
- Automated testing and CI.
- Cloud deployment.

The project is available through the GitHub repository, live dashboard, and deployed API.

**GitHub Repository:**

https://github.com/sandip1pandit/Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment

**Live Dashboard:**

https://real-predictive-maintenance-dashboard.streamlit.app/