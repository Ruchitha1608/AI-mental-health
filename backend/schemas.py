"""
schemas.py — Pydantic request/response models for the FastAPI backend.
"""

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """All inputs that the ML model expects."""

    age: float = Field(..., ge=10, le=100, description="Age in years")
    gender: str = Field(..., description="Female | Male | Other")
    education_level: str = Field(
        ..., description="HighSchool | Bachelor | Master | PhD | Other"
    )
    employment_status: str = Field(
        ..., description="Employed | Unemployed | Student | Self-Employed"
    )
    urban_or_rural: str = Field(..., description="Urban | Rural")
    monthly_income: float = Field(..., ge=0, description="Monthly income (₹ or $)")
    financial_stress: float = Field(..., ge=0, le=10, description="0–10 scale")
    work_hours_per_week: float = Field(..., ge=0, le=168, description="Hours/week")
    sleep_hours: float = Field(..., ge=0, le=24, description="Average sleep hours/night")
    exercise_hours_week: float = Field(..., ge=0, description="Exercise hours/week")
    screen_time_hours: float = Field(..., ge=0, le=24, description="Daily screen time (hours)")
    social_support_score: float = Field(..., ge=0, le=10, description="0–10 scale")
    alcohol_use_weekly: float = Field(..., ge=0, description="Drinks per week")
    academic_or_job_stress: float = Field(..., ge=0, le=10, description="0–10 scale")
    burnout_score: float = Field(..., ge=0, le=10, description="0–10 scale")
    avg_temperature_c: float = Field(..., description="Average local temperature (°C)")
    humidity_percent: float = Field(..., ge=0, le=100, description="Relative humidity %")
    air_quality_index: float = Field(..., ge=0, description="AQI value")
    social_media_hours: float = Field(..., ge=0, le=24, description="Daily social-media hours")
    gaming_hours: float = Field(..., ge=0, le=24, description="Daily gaming hours")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        allowed = {"Female", "Male", "Other"}
        if v not in allowed:
            raise ValueError(f"gender must be one of {allowed}")
        return v

    @field_validator("education_level")
    @classmethod
    def validate_education(cls, v: str) -> str:
        allowed = {"HighSchool", "Bachelor", "Master", "PhD", "Other"}
        if v not in allowed:
            raise ValueError(f"education_level must be one of {allowed}")
        return v

    @field_validator("employment_status")
    @classmethod
    def validate_employment(cls, v: str) -> str:
        allowed = {"Employed", "Unemployed", "Student", "Self-Employed"}
        if v not in allowed:
            raise ValueError(f"employment_status must be one of {allowed}")
        return v

    @field_validator("urban_or_rural")
    @classmethod
    def validate_location(cls, v: str) -> str:
        allowed = {"Urban", "Rural"}
        if v not in allowed:
            raise ValueError(f"urban_or_rural must be one of {allowed}")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 28,
                "gender": "Female",
                "education_level": "Bachelor",
                "employment_status": "Employed",
                "urban_or_rural": "Urban",
                "monthly_income": 45000,
                "financial_stress": 6,
                "work_hours_per_week": 50,
                "sleep_hours": 5.5,
                "exercise_hours_week": 1.5,
                "screen_time_hours": 8,
                "social_support_score": 4,
                "alcohol_use_weekly": 2,
                "academic_or_job_stress": 7,
                "burnout_score": 8,
                "avg_temperature_c": 30,
                "humidity_percent": 65,
                "air_quality_index": 120,
                "social_media_hours": 4,
                "gaming_hours": 1,
            }
        }
    }


class TopFeature(BaseModel):
    feature: str
    shap_value: float
    direction: str   # "increases risk" | "decreases risk"


class PredictionResponse(BaseModel):
    phq9_score: float = Field(..., description="Predicted PHQ-9 score (0–27)")
    severity: str = Field(..., description="Severity label")
    severity_level: int = Field(..., description="1=Minimal … 5=Severe")
    top_features: list[TopFeature] = Field(..., description="Top contributing features")
    recommendation: str = Field(..., description="Guidance based on severity")
    disclaimer: str = Field(
        default=(
            "This tool does not provide medical diagnosis. "
            "It is intended for informational purposes only. "
            "Please consult a qualified mental health professional for advice."
        )
    )
