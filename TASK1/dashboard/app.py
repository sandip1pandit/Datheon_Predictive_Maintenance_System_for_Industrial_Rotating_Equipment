import os

import requests
import streamlit as st
import plotly.graph_objects as go


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    layout="wide"
)


try:
    API_URL = st.secrets["PREDICTION_API_URL"]
except (KeyError, FileNotFoundError):
    API_URL = os.getenv(
        "PREDICTION_API_URL",
        "http://127.0.0.1:8000"
    )

st.title("Industrial Predictive Maintenance")
st.caption("AI-powered machine failure prediction dashboard")

# --------------------------------------------------
# API CONNECTION
# --------------------------------------------------

st.sidebar.header("API Configuration")
st.sidebar.write(f"API: {API_URL}")

try:
    health = requests.get(
        f"{API_URL}/health",
        timeout=5
    )
    if health.status_code == 200:
        st.sidebar.success("API Connected")
    else:
        st.sidebar.error("API is unhealthy")
except requests.RequestException:
    st.sidebar.error("API not reachable")

# --------------------------------------------------
# SENSOR INPUTS
# --------------------------------------------------

st.header("Machine Sensor Measurements")

with st.form("sensor_form"):

    col1, col2 = st.columns(2)

    with col1:
        air_temperature = st.slider(
            "Air Temperature (K)",
            250.0, 350.0, 300.0, 0.1
        )

        process_temperature = st.slider(
            "Process Temperature (K)",
            250.0, 400.0, 310.0, 0.1
        )

        rotational_speed = st.slider(
            "Rotational Speed (RPM)",
            1, 10000, 1500
        )

    with col2:
        torque = st.slider(
            "Torque (Nm)",
            0.0, 500.0, 40.0, 0.1
        )

        tool_wear = st.slider(
            "Tool Wear (minutes)",
            0.0, 1000.0, 100.0, 1.0
        )

    submitted = st.form_submit_button(
        "Predict Machine Failure",
        type="primary",
        width="stretch"
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    sensor_data = {
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear
    }

    try:
        with st.spinner("Analyzing machine condition..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=sensor_data,
                timeout=30
            )

            response.raise_for_status()
            result = response.json()["prediction"]

        probability = result["failure_probability"]
        failure = result["machine_failure"]
        status = result["status"]

        # Dashboard health indicator
        health_score = (1 - probability) * 100

        st.divider()
        st.header("Prediction Results")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Machine Health Indicator",
            f"{health_score:.2f}/100"
        )

        metric2.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

        metric3.metric(
            "Prediction",
            "Failure Risk" if failure else "Normal"
        )

        # Gauge
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=health_score,
                title={"text": "Model-derived Health Indicator"},
                number={"suffix": "/100"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "steps": [
                        {"range": [0, 50], "color": "#ef4444"},
                        {"range": [50, 80], "color": "#f59e0b"},
                        {"range": [80, 100], "color": "#22c55e"}
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 4},
                        "thickness": 0.75,
                        "value": health_score
                    }
                }
            )
        )

        st.plotly_chart(
            gauge,
            width="stretch"
        )

        # Alerts
        st.subheader("Machine Status")

        if failure:
            st.error(
                f"ALERT: {status}. "
                "The model has detected elevated failure risk. "
                "Inspect the machine and follow your maintenance procedure."
            )
        elif probability >= 0.20:
            st.warning(
                "Elevated model-estimated risk. "
                "Consider inspecting the machine."
            )
        else:
            st.success(
                "Machine classified as Normal by the model."
            )

        st.caption(
            "Health indicator and alert bands are dashboard interpretations "
            "of model probability, not certified equipment health measurements."
        )

        with st.expander("View submitted sensor readings"):
            st.json(sensor_data)

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Start the backend and try again."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"API request failed: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Unexpected API response: {error}")

