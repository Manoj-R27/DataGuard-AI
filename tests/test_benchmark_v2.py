import pandas as pd
import numpy as np
import pytest
from src.drift import holm_adjust, detect_drift
from src.data_loader import load_baseline
from src.evaluation import evaluate_detector

def test_holm_preserves_order_and_bounds():
    assert np.allclose(holm_adjust([.03,.001,.02]), [.04,.003,.04])

def test_schema_type_empty_and_all_null():
    ref=pd.DataFrame({"x":[1,2,3],"cat":["a","a","b"]})
    drift=detect_drift(ref,pd.DataFrame({"x":["s","t","v"],"cat":[None]*3}),include_multivariate=False)
    assert drift["drifted"]
    assert any(e["kind"]=="schema-drift" for e in drift["columns"])
    assert any(e["kind"]=="null-spike" for e in drift["columns"])
    with pytest.raises(ValueError):
        detect_drift(ref,ref.iloc[:0])

def test_heldout_controls_never_reuse_reference_rows(monkeypatch):
    calls=[]
    def spy(ref, cur, **kw):
        calls.append((set(ref.index),set(cur.index)))
        return {"drifted":False}
    monkeypatch.setattr("src.evaluation.detect_drift",spy)
    result=evaluate_detector(load_baseline().head(500),trials=3)
    assert len(calls)==57
    assert all(not (a&b) for a,b in calls)
    assert result["overall"]["total_trials"]==57
    assert result["clean_control"]["trials"]==3

def test_source_missing_markers_really_missing():
    frame=load_baseline()
    assert frame.occupation.isna().any()
    assert not (frame.occupation=="?").any()

def test_all_null_and_single_row_profiles_are_json_safe():
    import json
    from src.profiling import profile_batch
    data=pd.DataFrame({"x":[float("nan")],"y":[1]})
    json.dumps(profile_batch(data),allow_nan=False)
