import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET="income"

def _income_target(values):
    return values.astype(str).str.strip().eq(">50K").astype(int)

def fit_reference_model(baseline):
    features=baseline.drop(columns=[TARGET])
    numeric=features.select_dtypes(include="number").columns
    categorical=features.select_dtypes(exclude="number").columns
    prep=ColumnTransformer([
        ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),
        ("cat",make_pipeline(SimpleImputer(strategy="constant",fill_value="<MISSING>"),OneHotEncoder(handle_unknown="ignore")),categorical)
    ])
    model=make_pipeline(prep,LogisticRegression(max_iter=500))
    model.fit(features,_income_target(baseline[TARGET]))
    return model

def estimate_impact(model, baseline, current):
    """Reference-model proxy using held-out baseline and valid incoming schema."""
    features=baseline.drop(columns=[TARGET])
    missing=sorted(set(features)-set(current))
    changed=[c for c in features if c in current and pd.api.types.is_numeric_dtype(features[c]) != pd.api.types.is_numeric_dtype(current[c]) and current[c].notna().any()]
    if missing or changed:
        return {"status":"not_estimable","reason":"incompatible feature schema","missing":missing,"changed_types":changed,
                "mean_probability_shift":None,"prediction_rate_shift":None,"baseline_brier":None,"current_brier":None}
    incoming=current[features.columns].replace([np.inf,-np.inf],np.nan)
    baseline_prob=model.predict_proba(features)[:,1]
    current_prob=model.predict_proba(incoming)[:,1]
    labels=current[TARGET].astype(str).str.strip() if TARGET in current else None
    label_valid=labels is not None and labels.isin(["<=50K",">50K"]).all()
    return {"status":"proxy_estimate","mean_probability_shift":float(abs(current_prob.mean()-baseline_prob.mean())),
            "prediction_rate_shift":float(abs((current_prob>=.5).mean()-(baseline_prob>=.5).mean())),
            "baseline_brier":float(brier_score_loss(_income_target(baseline[TARGET]),baseline_prob)),
            "current_brier":float(brier_score_loss(_income_target(current[TARGET]),current_prob)) if label_valid else None}
