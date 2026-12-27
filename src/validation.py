from collections import defaultdict

from src.drift import detect_drift
from src.simulate import simulate_days


TRIALS = 30


def _metrics(true_positive, false_positive, false_negative, true_negative):
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_positive_rate = false_positive / (false_positive + true_negative) if false_positive + true_negative else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
    }


def evaluate_detector(reference, trials: int = TRIALS) -> dict:
    """Legacy endpoint now uses the same held-out protocol at obvious severity."""
    from src.evaluation import evaluate_detector as benchmark
    return benchmark(reference, trials=trials, severities=("obvious",))
