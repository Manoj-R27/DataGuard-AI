import pandas as pd
import numpy as np
from src.drift import detect_drift

def test_small_missingness_shift_detected_without_distribution_shift():
    ref = pd.DataFrame({"x": [1.] * 10000})
    incoming = ref.iloc[:3000].copy()
    incoming.iloc[:90, 0] = np.nan
    old = detect_drift(ref, incoming, include_multivariate=False, missingness_tests=False)
    new = detect_drift(ref, incoming, include_multivariate=False)
    assert not old["drifted"]
    assert new["drifted"]
    event = next(e for e in new["columns"] if e["kind"] == "null-spike")
    assert event["flagged"] and event["adjusted_p_value"] < .01
    assert event["current_null_rate"] == .03

def test_small_random_missing_difference_not_flagged():
    ref = pd.DataFrame({"x": [None] * 100 + [1.] * 900})
    incoming = pd.DataFrame({"x": [None] * 31 + [1.] * 269})
    assert not detect_drift(ref, incoming, include_multivariate=False)["drifted"]

def test_category_novelty_distinct_from_explicit_contract():
    ref = pd.DataFrame({"kind": ["a"] * 10000})
    incoming = pd.DataFrame({"kind": ["a"] * 2997 + ["b"] * 3})
    report = detect_drift(ref, incoming, include_multivariate=False)
    assert not report["drifted"]
    assert report["watches"][0]["count"] == 3
    checked = detect_drift(ref, incoming, include_multivariate=False,
                           allowed_categories={"kind": {"a"}})
    assert checked["drifted"]
    assert any(e["kind"] == "category-contract" and e["flagged"] for e in checked["columns"])

def test_reordering_is_not_schema_drift():
    ref = pd.DataFrame({"x": [1,2,3], "cat": ["a","b","a"]})
    result = detect_drift(ref, ref[["cat","x"]], include_multivariate=False)
    assert not result["drifted"]

def test_contract_and_schema_violation_high_priority():
    from src.alerts import build_alert
    from src.root_cause import rank_root_causes
    drift = {"overall_score": .01, "drifted": True, "columns": [
        {"column":"x", "kind":"distribution-shift","score":.02,"flagged":True},
        {"column":"status", "kind":"category-contract","score":.001,"flagged":True},
    ]}
    causes = rank_root_causes(drift)
    assert causes[0]["kind"]=="category-contract"
    assert build_alert(drift, causes, {})["severity"]=="High"
