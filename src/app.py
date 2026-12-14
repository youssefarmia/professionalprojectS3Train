from contextlib import asynccontextmanager
from functools import reduce
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "raw"


def load(name, cols):
    t = pd.read_sas(DATA / f"{name}.XPT", format="xport", encoding="infer")
    missing = [c for c in cols if c not in t.columns]
    if missing:
        print(f"WARNING {name}: columns not found: {missing}")
    return t[["SEQN"] + [c for c in cols if c in t.columns]]


def prepare_data():
    dpq = [f"DPQ0{i}0" for i in range(1, 10)]
    mcq = ["MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]

    def build_cycle(s):
        dfs = [
            load(f"DEMO_{s}", ["RIDAGEYR", "RIAGENDR", "INDFMPIR"]),
            load(f"BMX_{s}", ["BMXBMI"]),
            load(f"BPX_{s}", ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2",
                              "BPXSY3", "BPXDI3", "BPXPLS"]),
            load(f"TCHOL_{s}", ["LBXTC"]),
            load(f"GLU_{s}", ["LBXGLU"]),
            load(f"SLQ_{s}", ["SLD012", "SLD010H"]),
            load(f"PAQ_{s}", ["PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630",
                              "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660",
                              "PAQ665", "PAQ670", "PAD675", "PAD680"]),
            load(f"DBQ_{s}", ["DBQ700"]),
            load(f"MCQ_{s}", mcq),
            load(f"DIQ_{s}", ["DIQ010"]),
            load(f"BPQ_{s}", ["BPQ020"]),
            load(f"DPQ_{s}", dpq),
            load(f"SMQ_{s}", ["SMQ020"]),
        ]
        out = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), dfs)
        dupes = [c for c in out.columns if c.endswith(("_x", "_y"))]
        assert not dupes, f"Cycle {s}: a file is loaded twice, duplicate columns: {dupes}"
        return out

    df = pd.concat([build_cycle(s) for s in ["H", "I", "J"]], ignore_index=True)

    df["SLD010H"] = df["SLD010H"].replace({77: np.nan, 99: np.nan})
    df["SLD012"] = df["SLD012"].combine_first(df["SLD010H"])
    df = df.drop(columns="SLD010H")

    df = df[df["RIDAGEYR"].between(18, 30)]
    df["SMQ020"] = df["SMQ020"].replace({7: np.nan, 9: np.nan})
    df["PAD680"] = df["PAD680"].replace({7777: np.nan, 9999: np.nan})
    df["DBQ700"] = df["DBQ700"].replace({7: np.nan, 9: np.nan})

    def weekly(gate, days, mins):
        d = df[days].replace({77: np.nan, 99: np.nan})
        m = df[mins].replace({7777: np.nan, 9999: np.nan})
        return (d * m).where(df[gate] != 2, 0)

    vig = pd.concat([weekly("PAQ605", "PAQ610", "PAD615"),
                     weekly("PAQ650", "PAQ655", "PAD660")], axis=1).sum(axis=1, min_count=1)
    mod = pd.concat([weekly("PAQ620", "PAQ625", "PAD630"),
                     weekly("PAQ635", "PAQ640", "PAD645"),
                     weekly("PAQ665", "PAQ670", "PAD675")], axis=1).sum(axis=1, min_count=1)
    df["active_min_week"] = mod + 2 * vig

    base = ["RIDAGEYR", "RIAGENDR", "INDFMPIR", "BMXBMI",
            "BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3", "BPXPLS",
            "LBXTC", "LBXGLU", "SLD012", "PAD680", "DBQ700", "SMQ020", "active_min_week"]
    absent = [c for c in base if c not in df.columns]
    assert not absent, f"Columns missing from the merged table: {absent}"

    yn = lambda s: s.map({1: 1, 2: 0})
    phq = df[dpq].replace({7: np.nan, 9: np.nan}).sum(axis=1, min_count=9)
    sbp = df[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1)
    dbp = df[["BPXDI1", "BPXDI2", "BPXDI3"]].mean(axis=1)
    bp_known = sbp.notna() & dbp.notna()

    outcomes = {
        "cardiovascular": df[mcq[1:]].apply(yn).max(axis=1),
        "diabetes": yn(df["DIQ010"]),
        "hypertension": yn(df["BPQ020"]),
        "mental_strain": (phq >= 10).where(phq.notna()).astype(float),
        "arthritis": yn(df["MCQ160A"]),
        "elevated_bp": ((sbp >= 130) | (dbp >= 80)).where(bp_known).astype(float),
        "high_glucose": (df["LBXGLU"] >= 100).where(df["LBXGLU"].notna()).astype(float),
        "obesity": (df["BMXBMI"] >= 30).where(df["BMXBMI"].notna()).astype(float),
    }

    bp_cols = ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3"]
    drops = {
        "hypertension": bp_cols,
        "elevated_bp": bp_cols,
        "diabetes": ["LBXGLU"],
        "high_glucose": ["LBXGLU"],
        "obesity": ["BMXBMI"],
    }
    return df, outcomes, base, drops


class PersonData(BaseModel):
    RIDAGEYR: Optional[float] = Field(default=None, ge=18, le=30)
    RIAGENDR: Optional[float] = None
    MONTHLY_INCOME_EGP: Optional[float] = Field(default=None, ge=0)
    HEIGHT_CM: Optional[float] = Field(default=None, gt=0)
    WEIGHT_KG: Optional[float] = Field(default=None, gt=0)
    BPXSY1: Optional[float] = Field(default=None, gt=0)
    BPXDI1: Optional[float] = Field(default=None, gt=0)
    BPXPLS: Optional[float] = None
    LBXTC: Optional[float] = None
    LBXGLU: Optional[float] = None
    SLD012: Optional[float] = None
    PAD680: Optional[float] = None
    DBQ700: Optional[float] = None
    SMQ020: Optional[float] = None
    active_min_week: Optional[float] = None


MODELS: dict[str, object] = {}
MODEL_ERRORS: dict[str, str] = {}
FEATURES: dict[str, list[str]] = {}


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def train_models() -> None:
    MODELS.clear()
    MODEL_ERRORS.clear()
    FEATURES.clear()
    df, outcomes, base, drops = prepare_data()
    for name, target in outcomes.items():
        try:
            features = [column for column in base if column not in drops.get(name, [])]
            training = df[features].assign(target=target).dropna(subset=["target"])
            y = training.pop("target").astype(int)
            if y.nunique() < 2:
                raise ValueError("outcome has only one class")
            if int(y.sum()) < 50:
                raise ValueError("fewer than 50 positive cases")
            model = make_model().fit(training, y)
            MODELS[name] = model
            FEATURES[name] = features
        except Exception as exc:
            MODEL_ERRORS[name] = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        train_models()
    except Exception as exc:
        MODEL_ERRORS["dataset"] = str(exc)
    yield


app = FastAPI(title="Health Risk Dashboard", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    fields = [
        ("RIDAGEYR", "Age", 18, 30),
        ("RIAGENDR", "Sex (1=male, 2=female)", None, None),
        ("MONTHLY_INCOME_EGP", "Monthly household income (EGP)", None, None),
        ("HEIGHT_CM", "Height (cm)", None, None),
        ("WEIGHT_KG", "Weight (kg)", None, None),
        ("BPXSY1", "Systolic BP (mmHg)", None, None),
        ("BPXDI1", "Diastolic BP (mmHg)", None, None),
        ("BPXPLS", "Pulse", None, None),
        ("LBXTC", "Total cholesterol", None, None),
        ("LBXGLU", "Glucose", None, None),
        ("SLD012", "Sleep hours", None, None),
        ("PAD680", "Minutes sedentary/day", None, None),
        ("DBQ700", "Healthful diet (1-5)", None, None),
        ("SMQ020", "Smoker (1=yes, 2=no)", None, None),
        ("active_min_week", "Active minutes/week", None, None),
    ]
    inputs = "".join(
        f'<label>{label}<input name="{name}" type="number" step="any"'
        + (f' min="{minimum}"' if minimum is not None else "")
        + (f' max="{maximum}"' if maximum is not None else "")
        + "></label>"
        for name, label, minimum, maximum in fields
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Health Risk Dashboard</title>
<style>
:body {{ font-family: Arial, sans-serif; }}
body {{ margin: 0; background: #f3f6f4; color: #17352c; }}
main {{ max-width: 980px; margin: 24px auto; padding: 0 16px 40px; }}
h1 {{ margin: 0 0 16px; }}
form {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; background: white; border: 1px solid #d8e1dc; padding: 16px; }}
label {{ display: flex; flex-direction: column; gap: 6px; font-size: 14px; }}
input {{ box-sizing: border-box; width: 100%; height: 38px; border: 1px solid #aabbb2; padding: 8px; background: #fbfdfc; }}
button {{ grid-column: 1 / -1; height: 42px; border: 0; background: #176b4d; color: white; font-weight: 700; cursor: pointer; }}
#results {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-top: 16px; }}
.result {{ background: white; border-left: 5px solid #176b4d; padding: 14px; border-radius: 4px; }}
.result.error {{ border-left-color: #b33a3a; }}
.result strong {{ display: block; font-size: 20px; }}
small {{ color: #607069; }}
</style></head><body><main>
<h1>Health Risk Dashboard</h1>
<form id="person">{inputs}<button type="submit">Calculate chances</button></form>
<div id="results"></div>
</main>
<script>
const form = document.querySelector('#person');
const results = document.querySelector('#results');
form.addEventListener('submit', async event => {{
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form).entries());
  for (const key in data) data[key] = data[key] === '' ? null : Number(data[key]);
  results.innerHTML = '<div class="result"><small>Calculating...</small></div>';
  try {{
    const response = await fetch('/predict', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(data) }});
    const payload = await response.json();
    results.innerHTML = Object.entries(payload).map(([name, value]) =>
      typeof value === 'number'
        ? `<div class="result"><small>${{name.replaceAll('_', ' ')}}</small><strong>${{(value * 100).toFixed(1)}}%</strong></div>`
        : `<div class="result error"><small>${{name.replaceAll('_', ' ')}}</small><strong>ERROR</strong></div>`
    ).join('');
  }} catch (error) {{
    results.innerHTML = '<div class="result error"><strong>ERROR</strong><small>Prediction request failed</small></div>';
  }}
}});
</script></body></html>"""


@app.post("/predict")
def predict(person: PersonData) -> dict[str, float | str]:
    if "dataset" in MODEL_ERRORS:
        return {"ERROR": MODEL_ERRORS["dataset"]}

    data = person.model_dump()

    income = data.pop("MONTHLY_INCOME_EGP")
    height = data.pop("HEIGHT_CM")
    weight = data.pop("WEIGHT_KG")

    # Egypt monthly poverty income baseline: 10,000 EGP
    data["INDFMPIR"] = income / 10_000 if income is not None else None

    if height is not None and weight is not None:
        height_m = height / 100
        data["BMXBMI"] = weight / (height_m * height_m)
    else:
        data["BMXBMI"] = None

    systolic = data["BPXSY1"]
    diastolic = data["BPXDI1"]
    data["BPXSY2"] = systolic
    data["BPXDI2"] = diastolic
    data["BPXSY3"] = systolic
    data["BPXDI3"] = diastolic

    output: dict[str, float | str] = {}
    for name, model in MODELS.items():
        try:
            frame = pd.DataFrame([[data[column] for column in FEATURES[name]]], columns=FEATURES[name])
            probability = float(model.predict_proba(frame)[0, 1])
            if not np.isfinite(probability):
                raise ValueError("model returned a non-finite probability")
            output[name] = probability
        except Exception as exc:
            output[name] = f"ERROR: {exc}"

    if not MODELS:
        return {name: f"ERROR: {error}" for name, error in MODEL_ERRORS.items()} or {"ERROR": "No models were trained"}
    for name, error in MODEL_ERRORS.items():
        output[name] = f"ERROR: {error}"
    return output


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port="8000", reload=False)
