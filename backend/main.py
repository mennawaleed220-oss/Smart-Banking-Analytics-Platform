"""SmartBank AI prediction service.

Run from the repository root with:
python -m uvicorn backend.main:app --reload
"""

from __future__ import annotations

import __main__
from datetime import date, datetime, time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from backend.risk_pipeline import AFRIPRiskPipeline

from afrip_pipeline_classes import (
    DropColumnsTransformer,
    FeatureEngineeringTransformer,
    FinalPreprocessor,
    FrequencyEncoder,
    GenderEncoder,
    ThresholdClassifier,
)


# =========================================================
# Paths
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


# =========================================================
# Loan Request
# =========================================================

class LoanRequest(BaseModel):
    person_age: int = Field(ge=18, le=110)

    person_gender: Literal["female", "male"]

    person_education: Literal[
        "High School",
        "Associate",
        "Bachelor",
        "Master",
        "Doctorate",
    ]

    person_income: float = Field(gt=0, le=1_000_000)

    person_emp_exp: int = Field(ge=0, le=90)

    person_home_ownership: Literal[
        "RENT",
        "MORTGAGE",
        "OWN",
        "OTHER",
    ]

    loan_amnt: float = Field(gt=0)

    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]

    loan_int_rate: float = Field(ge=0, le=100)

    loan_percent_income: float = Field(ge=0, le=1)

    cb_person_cred_hist_length: int = Field(ge=0, le=90)

    credit_score: int = Field(ge=300, le=850)

    previous_loan_defaults_on_file: Literal["Yes", "No"]

    def to_frame(self) -> pd.DataFrame:

        payload = self.model_dump()

        payload["person_gender"] = (
            "female"
            if payload["person_gender"] == "female"
            else "male"
        )

        return pd.DataFrame([payload])


# =========================================================
# Fraud Request
# =========================================================

class FraudRequest(BaseModel):

    amount: float = Field(
        gt=0,
        alias="amt"
    )

    category: Literal[
        "entertainment",
        "food_dining",
        "gas_transport",
        "grocery_net",
        "grocery_pos",
        "health_fitness",
        "home",
        "kids_pets",
        "misc_net",
        "misc_pos",
        "personal_care",
        "shopping_net",
        "shopping_pos",
        "travel",
    ]

    merchant: str = Field(
        min_length=1,
        max_length=160
    )

    gender: Literal["F", "M"]

    job: str = Field(
        min_length=1,
        max_length=120
    )

    state: str = Field(
        min_length=2,
        max_length=2
    )

    date: date

    time: time

    date_of_birth: date

    @field_validator("state")
    @classmethod
    def normalize_state(cls, value: str) -> str:

        return value.upper()

    def to_frame(self) -> pd.DataFrame:

        transaction_time = datetime.combine(
            self.date,
            self.time
        )

        return pd.DataFrame([
            {
                "trans_date_trans_time":
                    transaction_time.isoformat(sep=" "),

                "dob":
                    self.date_of_birth.isoformat(),

                "amt":
                    self.amount,

                "category":
                    self.category,

                "merchant":
                    self.merchant,

                "gender":
                    self.gender,

                "job":
                    self.job,

                "state":
                    self.state,

                # The fraud feature engineering pipeline
                # expects these geographic columns.
                # The UI does not collect them.
                "lat":
                    0.0,

                "long":
                    0.0,

                "merch_lat":
                    0.0,

                "merch_long":
                    0.0,
            }
        ])


# =========================================================
# Restore old pickle classes
# =========================================================

def _restore_legacy_fraud_pickle_symbols() -> None:

    """
    The fraud pipeline was originally serialized
    from a notebook where these classes lived in __main__.
    """

    for cls in (
        FeatureEngineeringTransformer,
        DropColumnsTransformer,
        GenderEncoder,
        FrequencyEncoder,
        FinalPreprocessor,
        ThresholdClassifier,
    ):

        setattr(
            __main__,
            cls.__name__,
            cls
        )


# =========================================================
# Load Models
# =========================================================

def _load_models():

    try:

        # -------------------------
        # Loan model
        # -------------------------

        loan = joblib.load(
            MODELS
            / "loan"
            / "loan_model.pkl"
        )

        # -------------------------
        # Restore fraud pickle classes
        # -------------------------

        _restore_legacy_fraud_pickle_symbols()

        # -------------------------
        # Fraud model
        # -------------------------

        fraud = joblib.load(
            MODELS
            / "fraud"
            / "afrip_fraud_pipelinee.pkl"
        )

        # -------------------------
        # Risk model
        # -------------------------

        risk = joblib.load(
            MODELS
            / "fraud"
            / "afrip_risk_pipeline.pkl"
        )

        return loan, fraud, risk

    except Exception as exc:

        raise RuntimeError(
            f"Unable to load SmartBank model artifacts: {exc}"
        ) from exc


# =========================================================
# Load all models
# =========================================================

loan_model, fraud_model, risk_model = _load_models()


# =========================================================
# FastAPI App
# =========================================================

app = FastAPI(
    title="SmartBank AI API",
    version="1.0.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],

    allow_methods=["*"],

    allow_headers=["*"],
)


# =========================================================
# Health Check
# =========================================================

@app.get("/api/health")
def health():

    return {
        "status": "healthy",

        "models": {
            "loan": "ready",
            "fraud": "ready",
            "risk": "ready",
        },
    }


# =========================================================
# Loan Prediction
# =========================================================

@app.post("/api/loan/predict")
def predict_loan(request: LoanRequest):

    try:

        probability = float(
            loan_model.predict_proba(
                request.to_frame()
            )[0, 1]
        )

        approved = bool(
            probability >= 0.5
        )

        return {

            "approved":
                approved,

            "decision":
                "Eligible"
                if approved
                else "Review required",

            "approval_probability":
                round(
                    probability,
                    4
                ),

            "confidence":
                round(
                    max(
                        probability,
                        1 - probability
                    ),
                    4
                ),
        }

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Loan prediction failed."
        ) from exc


# =========================================================
# Fraud + Risk Prediction
# =========================================================

@app.post("/api/fraud/predict")
def predict_fraud(request: FraudRequest):

    try:

        # =================================================
        # Prepare DataFrame
        # =================================================

        frame = request.to_frame()


        # =================================================
        # Fraud Model
        # =================================================

        probability = float(
            fraud_model.predict_proba(
                frame
            )[0, 1]
        )

        flagged = bool(
            fraud_model.predict(
                frame
            )[0]
        )


        # =================================================
        # Risk Pipeline
        # =================================================

        transaction_time = datetime.combine(
            request.date,
            request.time
        )

        risk_result = risk_model.predict(
            {
                "amt": request.amount,

                "trans_date_trans_time":
                    transaction_time,
            }
        )


        # =================================================
        # Final Response
        # =================================================

        return {

            # Fraud
            "flagged":
                flagged,

            "decision":
                "Potential fraud"
                if flagged
                else "Low risk",

            "fraud_probability":
                round(
                    probability,
                    4
                ),

            "confidence":
                round(
                    max(
                        probability,
                        1 - probability
                    ),
                    4
                ),

            # Risk
            "risk":
                risk_result,
        }


    except Exception as exc:

        print(
            "Fraud/Risk prediction error:",
            repr(exc)
        )

        raise HTTPException(
            status_code=500,
            detail="Fraud/Risk prediction failed."
        ) from exc


# =========================================================
# Frontend
# =========================================================

app.mount(
    "/",
    StaticFiles(
        directory=ROOT / "frontend",
        html=True
    ),
    name="frontend"
)