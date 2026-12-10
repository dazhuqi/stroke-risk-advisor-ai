import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import METADATA_PATH, MODEL_PATH


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    pipeline = joblib.load(MODEL_PATH)
    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def add_engineered_features(raw_df: pd.DataFrame, bmi_cap: float = 60.0) -> pd.DataFrame:
    """Replicates exact feature engineering from notebooks/stroke_eda_and_modeling.ipynb."""
    df_feat = raw_df.copy()
    df_feat["bmi"] = df_feat["bmi"].clip(upper=bmi_cap)
    df_feat["age_group"] = pd.cut(
        df_feat["age"],
        bins=[-np.inf, 18, 40, 60, np.inf],
        labels=["Child", "Young_Adult", "Middle_Aged", "Senior"],
    ).astype(str)
    df_feat["bmi_category"] = pd.cut(
        df_feat["bmi"],
        bins=[-np.inf, 18.5, 25, 30, np.inf],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    ).astype(str)
    df_feat["high_glucose"] = np.where(df_feat["avg_glucose_level"] >= 140, 1, 0)
    df_feat["comorbidity_count"] = df_feat["hypertension"] + df_feat["heart_disease"]
    return df_feat


def classify_risk_level(probability: float) -> str:
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Moderate"
    return "Low"


def predict_stroke(patient_data: dict[str, Any]) -> dict[str, Any]:
    pipeline, metadata = load_model_bundle()
    bmi_cap = float(metadata.get("bmi_cap", 60.0))
    threshold = float(metadata.get("decision_threshold", 0.5))

    raw_df = pd.DataFrame([patient_data])
    prepared_df = add_engineered_features(raw_df, bmi_cap=bmi_cap)

    proba = float(pipeline.predict_proba(prepared_df)[0, 1])
    pred_class = int(proba >= threshold)
    risk_level = classify_risk_level(proba)

    return {
        "stroke_probability": round(proba, 4),
        "predicted_class": pred_class,
        "risk_level": risk_level,
        "decision_threshold": threshold,
        "model_name": metadata.get("model_name", "LogisticRegression"),
    }