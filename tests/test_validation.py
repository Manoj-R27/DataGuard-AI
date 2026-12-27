import pytest

from src.validation import _metrics, evaluate_detector


def test_validation_metrics_are_computed_from_confusion_counts():
    result = _metrics(8, 2, 2, 8)
    assert result["precision"] == 0.8
    assert result["recall"] == 0.8
    assert result["f1"] == pytest.approx(0.8)
    assert result["false_positive_rate"] == pytest.approx(0.2)


def test_validation_delegates_to_heldout_benchmark(monkeypatch):
    calls=[]
    def benchmark(frame, trials, severities):
        calls.append((frame,trials,severities))
        return {"trials":trials}
    monkeypatch.setattr("src.evaluation.evaluate_detector",benchmark)
    frame=object()
    assert evaluate_detector(frame,trials=3)=={"trials":3}
    assert calls==[(frame,3,("obvious",))]
