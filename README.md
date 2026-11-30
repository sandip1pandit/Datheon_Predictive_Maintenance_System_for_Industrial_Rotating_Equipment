# AI-Powered Predictive Maintenance System for Industrial Rotating Equipment

An end-to-end machine learning project that predicts potential industrial machine failures using sensor measurements, supervised learning, anomaly detection, and a REST API.

The system uses the AI4I 2020 Predictive Maintenance Dataset to build a Random Forest classification model and expose predictions through a Dockerized FastAPI application.

## Project Overview

Unexpected equipment failures can cause production downtime, maintenance costs, and operational disruption.

This project explores how machine learning can help identify potential machine failures from sensor measurements before they occur.

### Key Features

- Industrial sensor data ingestion and quality validation
- Exploratory Data Analysis (EDA) and failure analysis
- Feature engineering and outlier analysis
- Random Forest-based machine failure prediction
- Isolation Forest-based anomaly detection
- FastAPI REST API for real-time predictions
- Input validation using Pydantic
- Docker containerization
- Docker Compose deployment
- Automated Docker health checks

## Technology Stack

| Category            | Technologies                     |
| ------------------- | -------------------------------- |
| Language            | Python                           |
| Data Analysis       | Pandas, NumPy                    |
| Visualization       | Matplotlib, Seaborn              |
| Machine Learning    | Scikit-learn                     |
| Model Serialization | Joblib                           |
| API                 | FastAPI, Pydantic                |
| Server              | Uvicorn                          |
| Testing             | Pytest                           |
| Deployment          | Docker, Docker Compose           |
| Dataset             | AI4I 2020 Predictive Maintenance |

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

Dataset characteristics:

- 10,000 observations
- 14 original columns
- 5 main sensor measurements
- 339 machine failure records
- 9,661 normal records
- No missing values in the original dataset

The dataset is synthetic and designed to reflect predictive maintenance scenarios. It is useful for experimentation but does not represent actual operational telemetry from a specific factory.

## Machine Learning Pipeline

1. **Data Ingestion:** Load and validate the original dataset.
2. **Exploratory Data Analysis:** Examine sensor distributions, correlations, and failure patterns.
3. **Feature Engineering:** Create temperature difference and mechanical power features, and encode machine type.
4. **Outlier Analysis:** Identify unusual sensor measurements using the IQR method.
5. **Model Training:** Train and evaluate Random Forest and Isolation Forest models.
6. **Model Evaluation:** Use a stratified training, validation, and test split.
7. **Model Deployment:** Load the trained Random Forest model through FastAPI.

### Engineered Features

- Temperature difference = Process temperature − Air temperature
- Mechanical power = Torque × 2π × Rotational speed / 60

The supervised model uses seven numerical features and three machine-type indicator features.

## Model Performance

### Random Forest — Primary Classifier

The Random Forest classifier is the primary machine failure prediction model.

| Metric    | Test Result |
| --------- | ----------: |
| Accuracy  |         99% |
| Precision |        0.84 |
| Recall    |        0.75 |
| F1-score  |      0.7907 |

Test confusion matrix:

|                | Predicted Normal | Predicted Failure |
| -------------- | ---------------: | ----------------: |
| Actual Normal  |             1922 |                10 |
| Actual Failure |               17 |                51 |

The classification threshold was selected using validation data to optimize the F1-score.

### Isolation Forest — Anomaly Detection

Isolation Forest was implemented as a secondary anomaly detection approach.

| Metric    | Test Result |
| --------- | ----------: |
| Precision |        0.46 |
| Recall    |        0.26 |
| F1-score  |      0.3364 |
| Accuracy  |         96% |

Random Forest is used for the deployed prediction API.

*Note: These metrics are based on a synthetic dataset and should not be interpreted as guaranteed performance on real industrial equipment.*

## API Documentation

The application exposes a REST API using FastAPI.

### Available Endpoints

| Method | Endpoint   | Description                |
| ------ | ---------- | -------------------------- |
| GET    | `/`        | API welcome endpoint       |
| GET    | `/health`  | Check API and model health |
| POST   | `/predict` | Predict machine failure    |

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Prediction Request

**POST `/predict`**

Example JSON:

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

The example response illustrates the structure of the API response for a test input. Actual predictions depend on the supplied sensor values.

Input validation rejects invalid measurements, including negative rotational speed, with HTTP 422.

## Project Structure

```text
TASK1/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── random_forest.joblib
│   └── isolation_forest.joblib
│
├── notebooks/
│
├── outputs/
│
├── reports/
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── model_loader.py
│   │   └── prediction_service.py
│   │
│   ├── data_ingestion.py
│   ├── eda.py
│   ├── failure_analysis.py
│   ├── feature_engineering.py
│   ├── outlier_analysis.py
│   └── model_analysis.py
│
├── tests/
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── .gitignore
```

## Installation and Local Setup

Clone the repository:

```bash
git clone https://github.com/sandip1pandit/Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment.git
```

Navigate to the API project:

```bash
cd Datheon_Predictive_Maintenance_System_for_Industrial_Rotating_Equipment/TASK1
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the API:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Open the interactive documentation:

`http://127.0.0.1:8000/docs`

The trained Random Forest model must be present at `models/random_forest.joblib`. The raw training dataset is not included in the Git repository.

## Docker Deployment

Docker and Docker Compose are used to package and run the API consistently.

Make sure Docker Desktop is running.

From the `TASK1` directory, build and start the application:

```bash
docker compose up -d --build
```

Check the container:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs
```

Stop the application:

```bash
docker compose down
```

The Compose configuration includes an automated health check against the `/health` endpoint.

API address:

`http://127.0.0.1:8000`

Swagger documentation:

`http://127.0.0.1:8000/docs`

## Testing

Run the test suite from the `TASK1` directory:

```bash
pytest -v
```

The API test suite covers:

- Home endpoint
- Health endpoint
- Valid prediction requests
- Invalid sensor measurements
- Missing required input fields

## Current Project Status

- [x] Data ingestion and quality validation
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Outlier and anomaly analysis
- [x] Random Forest model training and evaluation
- [x] Isolation Forest implementation
- [x] FastAPI application
- [x] API input validation and testing
- [x] Docker image build
- [x] Docker Compose deployment
- [x] Docker health check
- [ ] Public cloud deployment
- [ ] Portfolio screenshots and demonstration

## Future Improvements

- Deploy the API to a free cloud hosting platform.
- Build an interactive monitoring dashboard.
- Add model monitoring and prediction logging.
- Implement automated model retraining.
- Explore real industrial sensor datasets.
- Add CI/CD automation with GitHub Actions.

## Author

**Sandip Pandit**

B.Tech Computer Science and Engineering

GitHub: [sandip1pandit](https://github.com/sandip1pandit)

---

*This project is developed for educational and portfolio purposes. Predictions should not be used as the sole basis for industrial safety or maintenance decisions.*