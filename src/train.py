from pathlib import Path
from functools import reduce

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import precision_recall_curve, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).resolve().parent.parent / "data" / "raw"

def load(name, cols):
    t = pd.read_sas(DATA / f"{name}.XPT", format="xport", encoding="infer")
    missing = [c for c in cols if c not in t.columns]
    if missing:
        print(f"!!!WARNING!!! {name}: columns not found: {missing}")
    return t[["SEQN"] + [c for c in cols if c in t.columns]]

dpq = [f"DPQ0{i}0" for i in range(1, 10)]
mcq = ["MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]

def build_cycle(s):                      # s = "H", "I" or "J"
    dfs = [
        load(f"DEMO_{s}",  ["RIDAGEYR", "RIAGENDR"]),
        load(f"BMX_{s}",   ["BMXBMI"]),
        load(f"BPX_{s}",   ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2",
                            "BPXSY3", "BPXDI3", "BPXPLS"]),
        load(f"TCHOL_{s}", ["LBXTC"]),
        load(f"GLU_{s}",   ["LBXGLU"]),
        load(f"SLQ_{s}",   ["SLD012", "SLD010H"]),
        load(f"PAQ_{s}",   ["PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630",
                            "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660",
                            "PAQ665", "PAQ670", "PAD675", "PAD680"]),
        load(f"DBQ_{s}",   ["DBQ700"]),
        load(f"MCQ_{s}",    mcq + ["MCQ010"]),
        load(f"GHB_{s}",    ["LBXGH"]),
        load(f"HDL_{s}",    ["LBDHDD"]),
        load(f"BIOPRO_{s}", ["LBXSUA"]),
        load(f"DIQ_{s}",   ["DIQ010"]),
        load(f"BPQ_{s}",   ["BPQ020"]),
        load(f"DPQ_{s}",   dpq),
        load(f"SMQ_{s}",   ["SMQ020"]),
    ]
    out = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), dfs)
    dupes = [c for c in out.columns if c.endswith(("_x", "_y"))]
    assert not dupes, f"Cycle {s}: a file is loaded twice, duplicate columns: {dupes}"
    return out

df = pd.concat([build_cycle(s) for s in ["H", "I", "J"]], ignore_index=True)

# sleep was recorded under a different name before 2017
df["SLD010H"] = df["SLD010H"].replace({77: np.nan, 99: np.nan})
df["SLD012"] = df["SLD012"].combine_first(df["SLD010H"])
df = df.drop(columns="SLD010H")

dupes = [c for c in df.columns if c.endswith(("_x", "_y"))]
assert not dupes, f"A file is loaded twice, duplicate columns: {dupes}"

df = df[df["RIDAGEYR"].between(18, 30)]
df["SMQ020"] = df["SMQ020"].replace({7: np.nan, 9: np.nan})
df["PAD680"] = df["PAD680"].replace({7777: np.nan, 9999: np.nan})
df["DBQ700"] = df["DBQ700"].replace({7: np.nan, 9: np.nan})
print("Ages 18-30:", df.shape)

def weekly(gate, days, mins):
    d = df[days].replace({77: np.nan, 99: np.nan})
    m = df[mins].replace({7777: np.nan, 9999: np.nan})
    return (d * m).where(df[gate] != 2, 0)   # a "No" answer means 0 minutes

vig = pd.concat([weekly("PAQ605", "PAQ610", "PAD615"),
                 weekly("PAQ650", "PAQ655", "PAD660")], axis=1).sum(axis=1, min_count=1)
mod = pd.concat([weekly("PAQ620", "PAQ625", "PAD630"),
                 weekly("PAQ635", "PAQ640", "PAD645"),
                 weekly("PAQ665", "PAQ670", "PAD675")], axis=1).sum(axis=1, min_count=1)
df["active_min_week"] = mod + 2 * vig   # vigorous minutes count double

base = ["RIDAGEYR", "RIAGENDR", "BMXBMI",
        "BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3", "BPXPLS",
        "LBXTC", "LBXGLU", "SLD012", "PAD680", "DBQ700", "SMQ020","active_min_week"]
absent = [c for c in base if c not in df.columns]
assert not absent, f"Columns missing from the merged table: {absent}"

yn = lambda s: s.map({1: 1, 2: 0})  
# 7/9 (refused/unknown) become NaN
phq = df[dpq].replace({7: np.nan, 9: np.nan}).sum(axis=1, min_count=9)

sbp = df[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1)
dbp = df[["BPXDI1", "BPXDI2", "BPXDI3"]].mean(axis=1)
bp_known = sbp.notna() & dbp.notna()

outcomes = {
    "cardiovascular": df[mcq[1:]].apply(yn).max(axis=1),
    "diabetes":       yn(df["DIQ010"]),
    "hypertension":   yn(df["BPQ020"]),
    "mental_strain":  (phq >= 10).where(phq.notna()).astype(float),
    "arthritis":      yn(df["MCQ160A"]),
    "elevated_bp":    ((sbp >= 130) | (dbp >= 80)).where(bp_known).astype(float),
    "high_glucose":   (df["LBXGLU"] >= 100).where(df["LBXGLU"].notna()).astype(float),
    "obesity":        (df["BMXBMI"] >= 30).where(df["BMXBMI"].notna()).astype(float),
}

bp_cols = ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3"]
drop = {
    "hypertension": bp_cols,
    "elevated_bp":  bp_cols,
    "diabetes":     ["LBXGLU"],
    "high_glucose": ["LBXGLU"],
    "obesity":      ["BMXBMI"],
}

male = df["RIAGENDR"] == 1

def flag(cond, col):
    return cond.where(df[col].notna()).astype(float)

outcomes.update({
    "prediabetes_a1c": flag(df["LBXGH"] >= 5.7, "LBXGH"),
    "low_hdl":         flag(df["LBDHDD"] < np.where(male, 40, 50), "LBDHDD"),
    "high_uric_acid":  flag(df["LBXSUA"] >= np.where(male, 7.0, 6.0), "LBXSUA"),
    "asthma":          yn(df["MCQ010"]),
})
drop["prediabetes_a1c"] = ["LBXGLU"]

for name, y in outcomes.items():
    print(f"{name:15s} labeled={y.notna().sum():5d}  positives={int(y.sum())}")
print()

def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000))

def best_cutoff(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])]

rng = np.random.default_rng(42)
rows = []

for name, y in outcomes.items():
    feats = [c for c in base if c not in drop.get(name, [])]
    d = df[feats].assign(y=y).dropna(subset=["y"])
    yy = d["y"].astype(int).reset_index(drop=True)
    X = d[feats].reset_index(drop=True)

    if yy.sum() < 50:
        rows.append({"outcome": name, "n": len(d), "pos": int(yy.sum()),
                     "note": "too few positives"})
        continue

    # 5-fold cross-validation: every person is predicted by a model that never saw them
    proba = np.zeros(len(yy))
    pred = np.zeros(len(yy), dtype=int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, yy):
        inner = cross_val_predict(make_model(), X.iloc[tr], yy.iloc[tr],
                                  cv=5, method="predict_proba")[:, 1]
        cut = best_cutoff(yy.iloc[tr], inner)          # cutoff from training data only
        m = make_model().fit(X.iloc[tr], yy.iloc[tr])
        proba[te] = m.predict_proba(X.iloc[te])[:, 1]
        pred[te] = (proba[te] >= cut).astype(int)

    # bootstrap: resample people 1,000 times to get 95% confidence intervals
    y_arr = yy.to_numpy()
    aucs, f1s = [], []
    for _ in range(1000):
        i = rng.integers(0, len(y_arr), len(y_arr))
        if y_arr[i].min() == y_arr[i].max():
            continue
        aucs.append(roc_auc_score(y_arr[i], proba[i]))
        f1s.append(f1_score(y_arr[i], pred[i]))

    prev = y_arr.mean()
    rows.append({
        "outcome": name, "n": len(d), "pos": int(y_arr.sum()),
        "base_F1": 2 * prev / (1 + prev),
        "F1": f1_score(y_arr, pred),
        "F1_95CI": f"{np.percentile(f1s, 2.5):.2f}-{np.percentile(f1s, 97.5):.2f}",
        "AUC": roc_auc_score(y_arr, proba),
        "AUC_95CI": f"{np.percentile(aucs, 2.5):.2f}-{np.percentile(aucs, 97.5):.2f}",
    })

print(pd.DataFrame(rows).round(2).to_string(index=False, na_rep=""))

import joblib

KEEP = ["elevated_bp", "hypertension", "prediabetes_a1c", "high_glucose",
        "low_hdl", "high_uric_acid", "obesity", "mental_strain"]
MODELS_DIR = DATA.parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

saved = {}
for name in KEEP:
    feats = [c for c in base if c not in drop.get(name, [])]
    d = df[feats].assign(y=outcomes[name]).dropna(subset=["y"])
    yy = d["y"].astype(int).reset_index(drop=True)
    X = d[feats].reset_index(drop=True)
    oof = cross_val_predict(make_model(), X, yy, cv=5, method="predict_proba")[:, 1]
    saved[name] = {
        "model": make_model().fit(X, yy),
        "feats": feats,
        "prevalence": float(yy.mean()),
        "auc": float(roc_auc_score(yy, oof)),
        "excluded": drop.get(name, []),
    }

joblib.dump(saved, MODELS_DIR / "risk_models.joblib")
print("Saved models:", list(saved))