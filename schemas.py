from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

NonnegativeCount = Annotated[int, Field(ge=0, le=2**31 - 1)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
RepaymentStatus = Annotated[int, Field(ge=-2, le=9)]
BillAmount = Annotated[float, Field(ge=-1e12, le=1e12, allow_inf_nan=False)]
PaymentAmount = Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False)]


class EmploymentStatus(StrEnum):
    fonctionnaire = "fonctionnaire"
    salarie_prive = "salarie_prive"
    auto_entrepreneur = "auto_entrepreneur"
    informel = "informel"
    sans_emploi = "sans_emploi"
    etudiant = "etudiant"


class CreditRiskRequest(BaseModel):
    user_id: str = Field(description="Unique customer identifier")
    age: int = Field(ge=18, le=100)
    income_mad: float = Field(ge=0, allow_inf_nan=False, description="Monthly income in MAD")
    employment_status: EmploymentStatus
    city: str = Field(description="Moroccan city")
    order_amount_mad: float = Field(gt=0, allow_inf_nan=False, description="Order value in MAD")
    bureau_risk_tier: int = Field(ge=1, le=5, description="1 (low) to 5 (high)")
    debt_to_income: Probability
    previous_orders: NonnegativeCount
    late_payments: NonnegativeCount
    num_open_accounts: NonnegativeCount
    account_age_days: NonnegativeCount
    has_cnss: int = Field(ge=0, le=1, description="Social coverage flag")
    phone_verified: int = Field(ge=0, le=1, description="Phone verified flag")

    @field_validator("late_payments")
    @classmethod
    def late_payments_not_exceed_orders(cls, value, info):
        previous_orders = info.data.get("previous_orders")
        if previous_orders is not None and value > previous_orders:
            raise ValueError("late_payments cannot exceed previous_orders")
        return value

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "user_id": "usr_001", "age": 30, "income_mad": 8500, "employment_status": "salarie_prive",
            "city": "Casablanca", "order_amount_mad": 3500, "bureau_risk_tier": 2, "debt_to_income": 0.25,
            "previous_orders": 6, "late_payments": 1, "num_open_accounts": 2, "account_age_days": 400,
            "has_cnss": 1, "phone_verified": 1,
        },
    })


class RiskDecision(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REVIEW = "REVIEW"


class CreditRiskResponse(BaseModel):
    user_id: str
    risk_score: Probability = Field(description="Simulated BNPL default score with the bundled model")
    decision: RiskDecision
    credit_limit_mad: float | None = None
    reason_codes: list[str] = Field(default_factory=list)
    model_version: str
    latency_ms: float | None = None


class CardDefaultRequest(BaseModel):
    user_id: str
    credit_limit: float = Field(ge=1, le=1e12, allow_inf_nan=False, description="Granted credit limit in NTD")
    repayment_status: list[RepaymentStatus] = Field(
        min_length=6, max_length=6, description="Six monthly statuses (UCI PAY codes, newest first)",
    )
    bill_amounts: list[BillAmount] = Field(
        min_length=6, max_length=6, description="Six monthly bill amounts in NTD, newest first",
    )
    payment_amounts: list[PaymentAmount] = Field(
        min_length=6, max_length=6, description="Six monthly payment amounts in NTD, newest first",
    )


class CardDefaultResponse(BaseModel):
    user_id: str
    default_probability: Probability = Field(description="Benchmark probability of default next month")
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    card_model_version: str
