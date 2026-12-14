from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
MODELS = joblib.load(HERE.parent / "models" / "risk_models.joblib")

LABELS = {
    "elevated_bp": "Elevated blood pressure (130/80 or higher)",
    "hypertension": "Told by a doctor you have high blood pressure",
    "obesity": "Obesity (BMI 30 or higher)",
    "high_glucose": "High fasting blood sugar (100 mg/dL or higher)",
    "mental_strain": "Depressive symptoms (PHQ-9 score of 10 or higher)",
    "prediabetes_a1c": "Prediabetes (HbA1c 5.7% or higher)",
    "low_hdl": "Low HDL ('good') cholesterol",
    "high_uric_acid": "High uric acid",
}

app = FastAPI(title="Student health risk estimator")


class Inputs(BaseModel):
    age: float = Field(ge=18, le=30)
    sex: int = Field(ge=1, le=2)                    # 1 = male, 2 = female
    height_cm: float = Field(gt=120, lt=230)
    weight_kg: float = Field(gt=30, lt=300)
    systolic: Optional[float] = Field(None, gt=60, lt=260)
    diastolic: Optional[float] = Field(None, gt=30, lt=160)
    heart_rate: Optional[float] = Field(None, gt=30, lt=220)
    cholesterol: Optional[float] = Field(None, gt=80, lt=500)
    glucose: Optional[float] = Field(None, gt=40, lt=500)
    sleep_hours: Optional[float] = Field(None, ge=0, le=24)
    sedentary_min: Optional[float] = Field(None, ge=0, le=1440)
    moderate_min_week: Optional[float] = Field(None, ge=0, le=5000)
    vigorous_min_week: Optional[float] = Field(None, ge=0, le=5000)
    diet_rating: Optional[int] = Field(None, ge=1, le=5)    # 1 excellent ... 5 poor
    ever_smoked: Optional[int] = Field(None, ge=1, le=2)    # 1 yes, 2 no


def to_features(p: Inputs) -> dict:
    f = {
        "RIDAGEYR": p.age,
        "RIAGENDR": p.sex,
        "BMXBMI": p.weight_kg / (p.height_cm / 100) ** 2,
        "BPXPLS": p.heart_rate,
        "LBXTC": p.cholesterol,
        "LBXGLU": p.glucose,
        "SLD012": p.sleep_hours,
        "PAD680": p.sedentary_min,
        "DBQ700": p.diet_rating,
        "SMQ020": p.ever_smoked,
    }
    for i in ("1", "2", "3"):                       # the model saw three BP readings
        f["BPXSY" + i] = p.systolic
        f["BPXDI" + i] = p.diastolic
    if p.moderate_min_week is not None or p.vigorous_min_week is not None:
        f["active_min_week"] = (p.moderate_min_week or 0) + 2 * (p.vigorous_min_week or 0)
    return f


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.post("/predict")
def predict(p: Inputs):
    feats = to_features(p)
    results = []
    for name, m in MODELS.items():
        row = {c: (np.nan if feats.get(c) is None else feats[c]) for c in m["feats"]}
        prob = float(m["model"].predict_proba(pd.DataFrame([row]))[0, 1])
        results.append({
            "key": name,
            "label": LABELS.get(name, name),
            "probability": prob,
            "typical": m["prevalence"],
            "auc": m["auc"],
            "excluded": m["excluded"],
        })
    return {"bmi": round(feats["BMXBMI"], 1), "results": results}
