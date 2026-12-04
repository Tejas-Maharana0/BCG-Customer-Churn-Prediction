from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.json"

# In-memory artifact cache to avoid reloading 170MB+ on every request
_cached_model = None
_cached_features: Optional[list[str]] = None


def get_features_list() -> list[str]:
    global _cached_features
    if _cached_features is None:
        if not FEATURES_PATH.exists():
            raise RuntimeError(
                f"Feature columns file is missing at {FEATURES_PATH}. "
                "Run train_model.py first to create models/feature_columns.json."
            )
        with open(FEATURES_PATH, "r", encoding="utf-8") as file:
            _cached_features = json.load(file)
    return _cached_features


def get_model():
    global _cached_model
    if _cached_model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model file is missing at {MODEL_PATH}. "
                "Run download_model.py or train_model.py first to create models/churn_model.joblib."
            )
        logger.info("Loading model artifact from disk...")
        _cached_model = joblib.load(MODEL_PATH)
        logger.info("Model artifact loaded and cached in memory.")
    return _cached_model


def load_artifacts():
    return get_model(), get_features_list()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up cache on startup if artifacts exist
    try:
        if FEATURES_PATH.exists():
            get_features_list()
        if MODEL_PATH.exists():
            get_model()
    except Exception as exc:
        logger.warning("Could not warm up model artifacts on startup: %s", exc)
    yield


app = FastAPI(
    title="BCG Customer Churn Prediction API",
    description="API for predicting customer churn using the trained ML model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]]


@app.get("/")
def home():
    return {
        "message": "BCG Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "features": "/features",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": MODEL_PATH.exists() and FEATURES_PATH.exists(),
        "model_loaded": _cached_model is not None,
    }


@app.get("/features")
def get_features():
    try:
        features = get_features_list()
        return {"features": features, "count": len(features)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.records:
        raise HTTPException(status_code=400, detail="Provide at least one record.")

    try:
        model, features = load_artifacts()
        input_df = pd.DataFrame(request.records)

        missing = [col for col in features if col not in input_df.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Required model features are missing.",
                    "missing_features": missing,
                },
            )

        # Select only required features in expected order
        input_df = input_df[features].copy()

        # Coerce to numeric and sanitize infinity values (aligns with train_model.py)
        input_df = input_df.apply(pd.to_numeric, errors="coerce")
        input_df = input_df.replace([float("inf"), float("-inf")], float("nan"))

        predictions = model.predict(input_df)

        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[:, 1].tolist()

        results = []
        for index, prediction in enumerate(predictions):
            item = {
                "prediction": int(prediction),
                "churn_label": "Yes" if int(prediction) == 1 else "No",
            }
            if probabilities is not None:
                item["churn_probability"] = round(float(probabilities[index]), 4)
            results.append(item)

        return {"count": len(results), "predictions": results}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
