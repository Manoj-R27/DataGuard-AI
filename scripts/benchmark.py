"""Reproduce the held-out Adult detector benchmark."""
import argparse
import json
from pathlib import Path
from src.data_loader import load_baseline
from src.evaluation import evaluate_detector

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=20)
    parser.add_argument("--policy", choices=("v2", "v3"), default="v3")
    parser.add_argument("--output",default=None)
    args=parser.parse_args()
    result=evaluate_detector(load_baseline(),trials=args.trials,missingness_tests=args.policy=="v3")
    out=Path(args.output or f"artifacts/benchmark-{args.policy}-run.json");out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ("benchmark_protocol","clean_control","by_severity","overall")},indent=2))
