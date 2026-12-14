from pathlib import Path
from functools import reduce

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve, f1_score, roc_auc_score


DATA = Path(__file__).resolve().parent.parent / "data" / "raw"

def load(name, cols):
    return pd.read_sas(DATA / f"{name}.XPT", format="xport")[["SEQN"] + cols]

dpq = [f"DPQ0{i}0" for i in range(1, 10)]
mcq = ["MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]

dfs = [
    load("DEMO_J", ["RIDAGEYR", "RIAGENDR"]),
    load("BPX_J", ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3", "BPXPLS"]),
    load("TCHOL_J", ["LBXTC"]),
    load("GLU_J",   ["LBXGLU"]),
    load("SLQ_J",   ["SLD012"]),
    load("PAQ_J",   ["PAD680"]),
    load("DBQ_J",   ["DBQ700"]),
    load("MCQ_J",   mcq),
    load("DIQ_J",   ["DIQ010"]),
    load("BPQ_J",   ["BPQ020"]),
    load("DPQ_J",   dpq),
]
df = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), dfs)
print([c for c in df.columns if "BMX" in c])
df = df[df["RIDAGEYR"].between(18,30)]
print("Ages 18-30:", df.shape)

yn = lambda s: s.map({1: 1, 2: 0})   # 7/9 (refused/unknown) become NaN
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
    "elevated_bp":  ((sbp >= 130) | (dbp >= 80)).where(bp_known).astype(float),
    "high_glucose": (df["LBXGLU"] >= 100).where(df["LBXGLU"].notna()).astype(float),
    "obesity":      (df["BMXBMI"] >= 30).where(df["BMXBMI"].notna()).astype(float),
}



for name, y in outcomes.items():
    print(f"{name:15s} labeled={y.notna().sum():5d}  positives={int(y.sum())}")
base = ["RIDAGEYR", "RIAGENDR", "BMXBMI", "BPXSY1", "BPXDI1", "BPXPLS",
        "LBXTC", "LBXGLU", "SLD012", "PAD680", "DBQ700"]
bp_cols = ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3"]
drop = {
    "hypertension": bp_cols,
    "elevated_bp":  bp_cols,
    "diabetes":     ["LBXGLU"],
    "high_glucose": ["LBXGLU"],
    "obesity":      ["BMXBMI"],
}

print(f"{'outcome':15s} {'n':>5s} {'pos':>4s} {'prev':>5s} {'cutoff':>6s} {'F1+':>5s}")

for name, y in outcomes.items():
    feats = [c for c in base if c not in drop.get(name, [])]
    d = df[feats].assign(y=y).dropna(subset=["y"])
    yy = d["y"].astype(int)

    if len(d) == 0 or yy.sum() < 50:
        print(f"{name:15s} skipped: only {int(yy.sum())} positives out of {len(d)}")
        continue

    X = d[feats]
    Xtr, Xte, ytr, yte = train_test_split(
        X, yy, test_size=0.2, random_state=42, stratify=yy)

    model = HistGradientBoostingClassifier(random_state=42)
    oof = cross_val_predict(model, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(ytr, oof)
    cutoff = t[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])]

    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= cutoff).astype(int)

    print(f"{name:15s} {len(d):5d} {int(yy.sum()):4d} {yy.mean():5.2f} "
          f"{cutoff:6.2f} {f1_score(yte, pred):5.2f}")