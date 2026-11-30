"""FastAPI application for fraud predictions."""
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "fraud_model.joblib"

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predicts whether a transaction is potentially fraudulent.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    transactions: list[dict[str, Any]] = Field(
        ..., min_length=1, description="List of transaction feature dictionaries"
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Train it first with: python -m src.train",
        )

    try:
        model = joblib.load(MODEL_PATH)
        expected = list(model.feature_names_in_)
        frame = pd.DataFrame(request.transactions)
        missing = [column for column in expected if column not in frame.columns]
        extra = [column for column in frame.columns if column not in expected]
        if missing or extra:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing, "unexpected_features": extra},
            )
        frame = frame[expected].apply(pd.to_numeric, errors="raise")
        labels = model.predict(frame)
        probabilities = model.predict_proba(frame)[:, 1]
    except HTTPException:
        raise
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    return {
        "predictions": [
            {
                "prediction": int(label),
                "label": "fraud" if int(label) == 1 else "normal",
                "fraud_probability": round(float(probability), 6),
            }
            for label, probability in zip(labels, probabilities)
        ]
    }
