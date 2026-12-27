from collections import OrderedDict
import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

_MODEL_CACHE = OrderedDict()
MAX_CACHE = 4


def multivariate_anomaly_rate(reference, current):
    columns = [c for c in reference if c in current and reference[c].notna().any()
               and pd.api.types.is_numeric_dtype(reference[c]) == pd.api.types.is_numeric_dtype(current[c])]
    if not columns or current.empty:
        return 0.
    numeric = reference[columns].select_dtypes(include="number").columns.tolist()
    categorical = [c for c in columns if c not in numeric]
    reference = reference[columns].replace([np.inf,-np.inf], np.nan)
    current = current[columns].replace([np.inf,-np.inf], np.nan)
    key = (tuple(columns), tuple(str(t) for t in reference.dtypes),
           hashlib.sha256(pd.util.hash_pandas_object(reference,index=True).to_numpy().tobytes()).hexdigest())
    if key not in _MODEL_CACHE:
        prep = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
            ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="<MISSING>"),
               OneHotEncoder(handle_unknown="ignore")), categorical)
        ])
        model = make_pipeline(prep, IsolationForest(n_estimators=50, contamination="auto",
                              random_state=42, max_samples=min(256,len(reference)), n_jobs=2))
        model.fit(reference)
        _MODEL_CACHE[key] = model
        if len(_MODEL_CACHE) > MAX_CACHE:
            _MODEL_CACHE.popitem(last=False)
    else:
        _MODEL_CACHE.move_to_end(key)
    return float(np.mean(_MODEL_CACHE[key].predict(current) == -1))
