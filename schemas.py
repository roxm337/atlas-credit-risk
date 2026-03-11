from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


class EmploymentStatus(str, Enum):
    fonctionnaire     = "fonctionnaire"
    salarie_prive     = "salarie_prive"
    auto_entrepreneur = "auto_entrepreneur"
    informel          = "informel"
    sans_emploi       = "sans_emploi"
    etudiant          = "etudiant"


class CreditRiskRequest(BaseModel):
    user_id: str = Field(..., description="Unique customer identifier")
    age:               int   = Field(..., ge=18, le=100)
    income_mad:        float = Field(..., ge=0,  description="Monthly income in MAD")
    employment_status: EmploymentStatus
    city:              str   = Field(..., description="Moroccan city")
    order_amount_mad: float = Field(..., gt=0, description="Order value in MAD")
    bureau_risk_tier:   int   = Field(..., ge=1, le=5, description="1 (low) - 5 (high)")
    debt_to_income:     float = Field(..., ge=0.0, le=1.0)
    previous_orders:    int   = Field(..., ge=0)
    late_payments:      int   = Field(..., ge=0)
    num_open_accounts:  int   = Field(..., ge=0)
    account_age_days:   int   = Field(..., ge=0)
    has_cnss:           int   = Field(..., ge=0, le=1, description="Social coverage flag")
    phone_verified:     int   = Field(..., ge=0, le=1, description="Phone verified flag")

    @field_validator("late_payments")
    @classmethod
    def late_payments_not_exceed_orders(cls, v, info):
        orders = info.data.get("previous_orders", 0)
        if v > orders:
            raise ValueError("late_payments cannot exceed previous_orders")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "usr_001",
                "age": 30,
                "income_mad": 8500.0,
                "employment_status": "salarie_prive",
                "city": "Casablanca",
                "order_amount_mad": 3500.0,
                "bureau_risk_tier": 2,
                "debt_to_income": 0.25,
                "previous_orders": 6,
                "late_payments": 1,
                "num_open_accounts": 2,
                "account_age_days": 400,
                "has_cnss": 1,
                "phone_verified": 1,
            }
        }
    }


class RiskDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REVIEW   = "REVIEW"


class CreditRiskResponse(BaseModel):
    user_id:         str
    risk_score:      float = Field(..., description="Default probability (0-1)")
    decision:        RiskDecision
    credit_limit_mad: Optional[float] = None
    reason_codes:    list[str]       = Field(default_factory=list)
    model_version:   str
    latency_ms:      Optional[float] = None


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    model_version: str
    uptime_seconds: float
