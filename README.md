# AI-Powered Predictive Maintenance System for Industrial Rotating Equipment

An end-to-end machine learning application that classifies potential industrial machine failures from sensor measurements. Built using Python, Scikit-learn, FastAPI, Streamlit, Docker, and GitHub Actions, with a live cloud deployment.

<p align="center">
  <a href="https://real-predictive-maintenance-dashboard.streamlit.app/">Live Dashboard</a> •
  <a href="https://predictive-maintenance-api-7dee.onrender.com/docs">API Documentation</a> •
  <a href="https://github.com/sandip1pandit/Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment">GitHub Repository</a>
</p>

---

## Project Overview

This project demonstrates an end-to-end predictive maintenance workflow using the AI4I 2020 Predictive Maintenance Dataset.

It uses machine sensor measurements to estimate whether a machine is likely to be classified as experiencing a failure. A trained Random Forest classifier powers a REST API, while an interactive Streamlit dashboard allows users to submit sensor readings and inspect predictions.

The application is containerized with Docker and deployed using Render and Streamlit Community Cloud.

## Live Application

| Component | Deployment |
|---|---|
| Interactive Dashboard | [Open Streamlit Dashboard](https://real-predictive-maintenance-dashboard.streamlit.app/) |
| FastAPI Backend | [Open API](https://predictive-maintenance-api-7dee.onrender.com/) |
| Swagger Documentation | [Explore API Docs](https://predictive-maintenance-api-7dee.onrender.com/docs) |
| API Health Check | [Check API Status](https://predictive-maintenance-api-7dee.onrender.com/health) |

**Note:** The Render free instance may sleep after inactivity. The first request can take some time while the service wakes up.

## Dashboard Preview

The interactive dashboard demonstrates three machine prediction scenarios based on submitted sensor readings.

### 1. Normal

![Dashboard - Normal Prediction](TASK1/screenshots/dashboard-normal.png)

### 2. Elevated Risk

![Dashboard - Elevated Risk](TASK1/screenshots/dashboard-elevated-risk.png)

### 3. Failure Risk

![Dashboard - Failure Risk](TASK1/screenshots/dashboard-failure-risk.png)

Each scenario displays the model's estimated failure probability, prediction status, and corresponding dashboard alert.

## API Documentation

FastAPI provides interactive Swagger documentation for testing the prediction endpoint.

![FastAPI Swagger Documentation](TASK1/screenshots/api-swagger.png)

## CI Pipeline

GitHub Actions automatically checks Python syntax and runs the API test suite on pushes and pull requests targeting the `main` branch.

![GitHub Actions Success](TASK1/screenshots/github-actions-success.png)

---

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

| Property | Value |
|---|---:|
| Total records | 10,000 |
| Total columns | 14 |
| Missing values | 0 |
| Duplicate records | 0 |
| Normal observations | 9,661 |
| Failure observations | 339 |
| Failure percentage | 3.39% |

The dataset contains machine sensor measurements, product information, and failure labels.

**Important dataset consideration:** Although UCI describes this dataset as multivariate time-series data, it has no explicit timestamp column. This implementation treats the observations as tabular data and performs supervised classification. It does not implement chronological forecasting or live telemetry monitoring.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit |
| API Communication | Requests |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |
| CI | GitHub Actions |
| Deployment | Render, Streamlit Community Cloud |

## Machine Learning Workflow

### 1. Data Ingestion and Validation

- Load the AI4I dataset.
- Validate required columns and data types.
- Check missing values and duplicate records.
- Generate a data quality report.

### 2. Exploratory Data Analysis

- Analyze failure and normal observation distributions.
- Explore sensor measurement distributions.
- Compare sensor readings between normal and failure observations.
- Generate correlation and feature analysis visualizations.

### 3. Feature Engineering

The project creates two additional sensor-derived features:

**Temperature Difference**

`Temperature difference = Process temperature - Air temperature`

**Mechanical Power**

`Mechanical power = Torque × 2π × Rotational speed / 60`

Categorical machine type is one-hot encoded.

Identifiers and individual failure-mode labels are excluded from the model features to reduce data leakage.

### 4. Model Training

Two machine learning approaches were implemented:

- **Random Forest Classifier:** Primary supervised failure classification model.
- **Isolation Forest:** Secondary anomaly detection experiment.

The Random Forest model uses class weighting to address the dataset's imbalanced failure distribution.

The dataset is split into stratified training, validation, and test sets:

- Training: 60%
- Validation: 20%
- Testing: 20%

The classification threshold is selected using validation data rather than relying only on the default threshold of 0.5.

## Model Performance

### Random Forest — Primary Model

Test-set performance:

| Metric | Result |
|---|---:|
| Accuracy | 99% |
| Precision | 0.84 |
| Recall | 0.75 |
| F1-score | 0.7907 |

**Confusion Matrix**

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1,922 | 10 |
| Actual Failure | 17 | 51 |

The model identifies 51 out of 68 failure observations in the test set.

Accuracy alone can be misleading because failures represent only a small proportion of the dataset. Precision, recall, and F1-score are therefore also reported.

### Isolation Forest — Secondary Model

| Metric | Result |
|---|---:|
| Accuracy | 96% |
| Precision | 0.46 |
| Recall | 0.26 |
| F1-score | 0.3364 |

The Isolation Forest model serves as an additional anomaly detection experiment. The Random Forest classifier is the primary model used by the deployed API.

### Feature Importance

The Random Forest model identified the following important features:

| Feature | Importance |
|---|---:|
| Torque | 0.2158 |
| Mechanical Power | 0.2058 |
| Rotational Speed | 0.2051 |
| Tool Wear | 0.1738 |
| Temperature Difference | 0.0927 |
| Air Temperature | 0.0660 |
| Process Temperature | 0.0408 |

Feature importance describes the model's use of features; it does not establish physical causation.

---

## FastAPI Backend

The trained Random Forest model is integrated into a FastAPI application.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome information |
| GET | `/health` | API and model health status |
| POST | `/predict` | Predict machine failure risk |

### Example Prediction Request

```json
{
  "air_temperature": 300,
  "process_temperature": 310,
  "rotational_speed": 1500,
  "torque": 40,
  "tool_wear": 100
}
```

### Example Response

```json
{
  "success": true,
  "prediction": {
    "machine_failure": 0,
    "failure_probability": 0.0,
    "status": "Normal"
  }
}
```

The API validates incoming sensor values using Pydantic before making predictions.

## Interactive Streamlit Dashboard

The dashboard provides:

- API connectivity and health status.
- Sensor input controls.
- Machine failure predictions.
- Failure probability visualization.
- Model-estimated health indicator.
- Normal and elevated-risk alerts.
- Submitted sensor readings.

The displayed health indicator is calculated from the model's estimated failure probability. It is a dashboard interpretation, not a certified equipment health measurement or an independently validated remaining-useful-life estimate.

## Docker Deployment

The application includes Docker configuration for both the FastAPI backend and Streamlit dashboard.

Run the complete application locally using Docker Compose:

```powershell
cd TASK1

docker compose up -d --build
```

Access the services:

- Dashboard: http://localhost:8501
- API: http://localhost:8000
- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/health

Check running containers:

```powershell
docker compose ps
```

Stop the services:

```powershell
docker compose down
```

## Local Installation

### Prerequisites

- Python 3.12
- Git
- Docker Desktop (for containerized execution)

### 1. Clone the Repository

```powershell
git clone https://github.com/sandip1pandit/Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment.git

cd Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip

python -m pip install -r .\TASK1\requirements.txt

python -m pip install -r .\TASK1\dashboard\requirements.txt
```

### 4. Start the FastAPI Backend

From the repository root:

```powershell
uvicorn src.api.main:app --app-dir .\TASK1 --host 127.0.0.1 --port 8000 --reload
```

### 5. Start the Dashboard

Open another PowerShell terminal from the repository root:

```powershell
$env:PREDICTION_API_URL = "http://127.0.0.1:8000"

python -m streamlit run .\TASK1\dashboard\app.py
```

Open http://localhost:8501 in your browser.

### 6. Run Tests

From the repository root:

```powershell
python -m pytest .\TASK1\tests\ -v
```

---

## Project Structure

```text
Datheon_Predictive_Maintenance_System/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── TASK1/
│   ├── dashboard/
│   │   ├── app.py
│   │   └── requirements.txt
│   │
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   │
│   ├── models/
│   │   └── random_forest.joblib
│   │
│   ├── notebooks/
│   ├── outputs/
│   ├── reports/
│   ├── screenshots/
│   │   ├── dashboard-normal.png
│   │   ├── dashboard-elevated-risk.png
│   │   ├── api-swagger.png
│   │   └── github-actions-success.png
│   │
│   ├── src/
│   │   ├── api/
│   │   │   ├── main.py
│   │   │   ├── schemas.py
│   │   │   ├── model_loader.py
│   │   │   └── prediction_service.py
│   │   │
│   │   ├── data_ingestion.py
│   │   ├── eda.py
│   │   ├── failure_analysis.py
│   │   ├── feature_engineering.py
│   │   ├── outlier_analysis.py
│   │   └── model_analysis.py
│   │
│   ├── tests/
│   │   └── test_api.py
│   │
│   ├── Dockerfile
│   ├── Dockerfile.dashboard
│   ├── docker-compose.yml
│   └── requirements.txt
│
├── README.md
└── .gitignore
```

*Generated data, raw dataset files, and the secondary Isolation Forest model may be excluded from Git through `.gitignore`.*

## Testing and Continuous Integration

The API test suite covers:

- Home endpoint.
- Model health endpoint.
- Valid prediction requests.
- Invalid sensor values.
- Missing required input fields.

GitHub Actions runs automated checks on pushes and pull requests to `main`.

**Latest verified test result:** 5 API tests passed.

## Limitations and Future Improvements

- The dataset is synthetic and may not represent every real industrial environment.
- The current model performs tabular classification, not time-series forecasting.
- Predictions depend on the quality and representativeness of the training dataset.
- The failure probability is a model estimate, not a guaranteed real-world probability.
- The dashboard does not connect to physical sensors or industrial control systems.

Potential future improvements:

- Evaluate additional classification algorithms.
- Perform time-aware validation using a dataset with genuine timestamps.
- Integrate real-time sensor streams.
- Add model monitoring and data drift detection.
- Add explainability using SHAP.
- Explore remaining useful life estimation with suitable run-to-failure data.

## Author

**Sandip Pandit**

B.Tech Computer Science and Engineering

GitHub: [sandip1pandit](https://github.com/sandip1pandit)

---

## Disclaimer

This project is developed for educational, experimentation, and portfolio demonstration purposes. Model predictions should not be used as the sole basis for industrial maintenance or safety-critical decisions. The system is not a certified industrial monitoring or predictive maintenance solution.