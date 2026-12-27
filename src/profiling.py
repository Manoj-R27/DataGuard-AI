import pandas as pd
import math


def finite(value):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None

def profile_batch(frame: pd.DataFrame) -> dict:
    profiles = {}
    for column in frame.columns:
        series = frame[column]
        numeric = pd.api.types.is_numeric_dtype(series)
        profiles[column] = {"dtype": str(series.dtype), "null_rate": float(series.isna().mean()), "cardinality": int(series.nunique(dropna=True)), "mean": finite(series.mean()) if numeric else None, "std": finite(series.std()) if numeric else None, "min": finite(series.min()) if numeric else None, "max": finite(series.max()) if numeric else None, "top_values": {str(k):int(v) for k,v in series.value_counts(dropna=True).head(10).items()}}
    return profiles
