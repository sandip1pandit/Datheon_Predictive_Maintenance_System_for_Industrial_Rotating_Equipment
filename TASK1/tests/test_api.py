
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"
    assert result["model"] == "Random Forest"
    assert result["model_loaded"] is True


def test_valid_prediction():
    payload = {
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": 100,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["success"] is True
    assert result["prediction"]["machine_failure"] in [0, 1]
    assert 0 <= result["prediction"]["failure_probability"] <= 1


def test_invalid_rotational_speed():
    payload = {
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": -100,
        "torque": 40,
        "tool_wear": 100,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_sensor_value():
    payload = {
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
