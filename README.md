# AI-Powered Predictive Maintenance System for Industrial Rotating Equipment

An end-to-end machine learning project that predicts potential industrial machine failures using sensor measurements, supervised learning, anomaly detection, an interactive dashboard, and a REST API.

The system uses the **AI4I 2020 Predictive Maintenance Dataset** to train a Random Forest classification model and exposes predictions through a Dockerized FastAPI application with a Streamlit monitoring dashboard.

---

## Project Overview

Unexpected equipment failures can cause production downtime, maintenance costs, and operational disruption.

This project explores how machine learning can help identify potential machine failures from sensor measurements before they occur.

The system follows an end-to-end machine learning workflow, from data ingestion and exploratory analysis to model development, API integration, dashboard visualization, and containerized deployment.

### Key Features

- Industrial sensor data ingestion and quality validation
- Exploratory Data Analysis (EDA) and failure analysis
- Feature engineering and outlier analysis
- Random Forest-based machine failure prediction
- Isolation Forest-based anomaly detection
- Stratified model training and evaluation
- FastAPI REST API for machine failure predictions
- Input validation using Pydantic
- Interactive Streamlit monitoring dashboard
- Five interactive machine sensor controls
- Machine health indicator and failure probability visualization
- Machine status and risk alerts
- API health monitoring
- Docker containerization
- Multi-container Docker Compose deployment
- Automated Docker health checks

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| API Development | FastAPI, Pydantic |
| API Server | Uvicorn |
| Interactive Dashboard | Streamlit |
| HTTP Communication | Requests |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Container Orchestration | Docker Compose |
| Dataset | AI4I 2020 Predictive Maintenance Dataset |
