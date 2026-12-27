"""Paired v2/v3 benchmark. No tuning on the evaluation batches.

Column reorder and unchanged injections are explicit negative controls, not
missed corruption alarms. Only the statistical/default policy is compared;
optional owner-supplied contracts are tested separately.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split
from src.data_loader import load_baseline
from src.drift import detect_drift
from src.simulate import SEVERITY_LEVELS, simulate_days


def compare(frame, trials=12, extra_controls=20):
    # Different split and seeds from v2's published benchmark; not an
    # external dataset and public Adult data has been used during development.
    ref, held = train_test_split(frame, test_size=.40, random_state=271)
    n = min(len(held), 3000)
    cases = []
    for seed in range(1000, 1000 + trials + extra_controls):
        batch = held.sample(n=n, random_state=seed)
        cases.append((seed, "clean", "control", False, batch))
        if seed >= 1000 + trials:
            continue
        for tier in SEVERITY_LEVELS:
            for _, modified, truth in simulate_days(batch, seed=seed, severity=tier)[1:]:
                kind = truth["injections"][0]["kind"]
                changed = not modified.reindex(sorted(modified.columns), axis=1).equals(
                    batch.reindex(sorted(batch.columns), axis=1))
                cases.append((seed, kind, tier, changed, modified))
    result = []
    for seed, kind, tier, changed, batch in cases:
        old = detect_drift(ref, batch, include_multivariate=False, missingness_tests=False)
        new = detect_drift(ref, batch, include_multivariate=False)
        result.append({"seed":seed,"kind":kind,"severity":tier,"changed":changed,
                       "v2":old["drifted"],"v3":new["drifted"],
                       "v3_watches":len(new["watches"])})
    def aggregate(records, which):
        tp = sum(r["changed"] and r[which] for r in records)
        fn = sum(r["changed"] and not r[which] for r in records)
        fp = sum(not r["changed"] and r[which] for r in records)
        tn = sum(not r["changed"] and not r[which] for r in records)
        return {"tp":tp,"fn":fn,"fp":fp,"tn":tn,
                "sensitivity":tp/(tp+fn) if tp+fn else None,
                "false_alarm_rate":fp/(fp+tn) if fp+tn else None}
    def both(records):
        return {v:aggregate(records,v) for v in ("v2","v3")}
    groups = defaultdict(list)
    for record in result:
        groups[f'{record["severity"]}/{record["kind"]}'].append(record)
    return {"protocol":{"reference_rows":len(ref),"heldout_rows":len(held),
                        "batch_rows":n,"injection_seeds":trials,"extra_clean_seeds":extra_controls,
                        "split_seed":271,"source":"UCI Adult; disjoint reference and holdout; overlapping resampled batches; simulated changes; contracts excluded"},
            "overall":both(result),
            "by_severity":{tier:both([r for r in result if r["severity"]==tier]) for tier in ("control", *SEVERITY_LEVELS)},
            "by_case":{key:both(group) for key, group in groups.items()},
            "cases":result}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--extra-controls", type=int, default=20)
    p.add_argument("--output", default="artifacts/benchmark-v3.json")
    a=p.parse_args()
    r=compare(load_baseline(), a.trials, a.extra_controls)
    Path(a.output).write_text(json.dumps(r, indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="cases"}, indent=2))
