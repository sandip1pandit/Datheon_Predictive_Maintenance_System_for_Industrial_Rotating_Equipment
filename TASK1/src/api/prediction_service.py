
import numpy as np
import pandas as pd

from src.api.model_loader import load_model


# Load model once when this module is imported
model, threshold, features = load_model()


def predict_machine_failure(sensor_data):
    """
    Predict machine failure using sensor readings.
    """

    # Calculate engineered features
    temperature_difference = (
        sensor_data.process_temperature
        - sensor_data.air_temperature
    )

    mechanical_power = (
        sensor_data.torque
        * 2
        * np.pi
        * sensor_data.rotational_speed
        / 60
    )

    # Prepare model input
    input_data = {
        "Air temperature [K]": sensor_data.air_temperature,
        "Process temperature [K]": sensor_data.process_temperature,
        "Rotational speed [rpm]": sensor_data.rotational_speed,
        "Torque [Nm]": sensor_data.torque,
        "Tool wear [min]": sensor_data.tool_wear,
        "Temperature difference [K]": temperature_difference,
        "Mechanical power [W]": mechanical_power,
    }

    # Preserve the exact training feature order
    input_df = pd.DataFrame(
        [input_data],
        columns=features,
    )

    # Predict failure probability
    failure_probability = model.predict_proba(input_df)[0][1]

    # Apply the validation-selected threshold
    prediction = int(failure_probability >= threshold)

    return {
        "machine_failure": prediction,
        "failure_probability": round(
            float(failure_probability), 4
        ),
        "status": (
            "Failure risk detected"
            if prediction == 1
            else "Normal"
        ),
    }
