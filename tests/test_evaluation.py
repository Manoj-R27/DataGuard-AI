import pytest
from src.data_loader import load_baseline
from src.evaluation import calculate_metrics, evaluate_detector

def test_calculate_metrics():
    m=calculate_metrics(10,2,2,10)
    assert m["precision"]==pytest.approx(10/12,rel=.001)
    assert m["recall"]==pytest.approx(10/12,rel=.001)
    assert m["false_positive_rate"]==pytest.approx(2/12,rel=.001)

def test_evaluation_reports_real_counts():
    result=evaluate_detector(load_baseline(),trials=2)
    assert result["overall"]["total_trials"]==38
    assert set(result["by_severity"])=={"subtle","moderate","obvious"}
    assert result["by_corruption_and_severity"]["schema-drift"]["obvious"]["recall"]==1
    assert 0 <= result["clean_control"]["false_positive_rate"] <= 1
