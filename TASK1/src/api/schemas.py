
from pydantic import BaseModel, Field


class SensorInput(BaseModel):
    air_temperature: float = Field(
        ..., ge=250, le=350,
        description="Air temperature in Kelvin",
    )

    process_temperature: float = Field(
        ..., ge=250, le=400,
        description="Process temperature in Kelvin",
    )

    rotational_speed: float = Field(
        ..., gt=0, le=10000,
        description="Rotational speed in RPM",
    )

    torque: float = Field(
        ..., ge=0, le=500,
        description="Torque in Newton-metres",
    )

    tool_wear: float = Field(
        ..., ge=0, le=1000,
        description="Tool wear in minutes",
    )
    model_config = {
        "json_schema_extra": {
            "example": {
                "air_temperature": 300,
                "process_temperature": 310,
                "rotational_speed": 1500,
                "torque": 40,
                "tool_wear": 100
            }
        }
    }
class PredictionResult(BaseModel):
    machine_failure: int = Field(
        ...,
        description="0 = Normal, 1 = Failure risk detected",
    )

    failure_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Predicted probability of machine failure",
    )

    status: str


class PredictionResponse(BaseModel):
    success: bool
    prediction: PredictionResult
