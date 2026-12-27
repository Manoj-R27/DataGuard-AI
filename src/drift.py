"""Batch-level drift detection with effect sizes and Holm family-wise correction."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, ks_2samp
from src.multivariate_drift import multivariate_anomaly_rate


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    if not len(values):
        return values
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))))
    return adjusted


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha: float = .01,
                 include_multivariate=True, *, missingness_tests=True,
                 allowed_categories: dict[str, set[str]] | None = None) -> dict:
    """Separate statistical alarms, hard data-contract violations and novelty watches.

    The optional category contract is supplied by a data owner, not inferred
    from a sample. missingness_tests=False reproduces the v2 alarm policy.
    """
    if reference.empty or current.empty:
        raise ValueError("Reference and incoming batches must contain rows")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    events, statistical, watches = [], [], []
    allowed_categories = allowed_categories or {}
    for column in sorted(set(reference.columns) | set(current.columns)):
        if column not in reference or column not in current:
            events.append(_event(column, "schema-drift", 1.0, True, "missing or unexpected column"))
            continue
        left, right = reference[column], current[column]
        left_null, right_null = int(left.isna().sum()), int(right.isna().sum())
        left_rate, right_rate = left_null / len(left), right_null / len(right)
        null_delta = abs(left_rate - right_rate)
        if missingness_tests:
            # A two-sided test of missing vs present. A missingness change may
            # occur even when the distribution of the remaining values is stable.
            counts = [[left_null, len(left) - left_null],
                      [right_null, len(right) - right_null]]
            p_null = float(fisher_exact(counts).pvalue) if null_delta else 1.
            event = _event(column, "null-spike", null_delta, null_delta >= .10,
                           f"missingness {left_rate:.2%} → {right_rate:.2%}; Fisher p={p_null:.5g}")
            event.update(p_value=p_null, minimum_effect=.01,
                         reference_null_rate=left_rate, current_null_rate=right_rate)
            statistical.append(event)
            events.append(event)
        elif null_delta >= .10:
            events.append(_event(column, "null-spike", null_delta, True, "absolute null-rate change"))
        if column in allowed_categories:
            nonnull = right.dropna().astype(str)
            invalid = int((~nonnull.isin(allowed_categories[column])).sum())
            if invalid:
                events.append(_event(column, "category-contract", invalid / len(right), True,
                                     f"{invalid} values violate the declared allowed-category contract"))
        numeric = pd.api.types.is_numeric_dtype(left)
        if numeric != pd.api.types.is_numeric_dtype(right) and right.notna().any():
            events.append(_event(column, "schema-drift", 1., True, "numeric/categorical type changed"))
            continue
        if not left.notna().any() or not right.notna().any():
            continue
        if numeric:
            l = left.dropna().to_numpy(dtype=float); r = right.dropna().to_numpy(dtype=float)
            if not np.isfinite(l).all() or not np.isfinite(r).all():
                events.append(_event(column, "invalid-value", 1., True, "nonfinite numeric value"))
                continue
            stat, p = ks_2samp(l, r)
            event = _event(column, "distribution-shift", stat, False, f"KS p={p:.5g}")
            min_effect = .025
        else:
            lc = left.dropna().astype(str).value_counts()
            rc = right.dropna().astype(str).value_counts()
            table = pd.concat([lc.rename("reference"), rc.rename("current")], axis=1).fillna(0)
            normalized = table / table.sum()
            stat = float((normalized.reference - normalized.current).abs().sum() / 2)
            # Pool sparse levels before Pearson chi-square to avoid tiny expected counts.
            rare = table.sum(axis=1) * min(table.sum()) / table.to_numpy().sum() < 5
            if rare.any():
                pooled = table[rare].sum().to_numpy().reshape(1, 2)
                counts = np.vstack([table[~rare].to_numpy(), pooled])
            else:
                counts = table.to_numpy()
            _, p, _, _ = chi2_contingency(counts, correction=False) if len(counts) > 1 else (0.,1.,0,None)
            unseen = float(rc[~rc.index.isin(lc.index)].sum() / rc.sum())
            if 0 < unseen < .005:
                watches.append({"column": column, "kind": "novel-category-watch",
                                "count": int(rc[~rc.index.isin(lc.index)].sum()),
                                "fraction": unseen,
                                "detail": "Not statistically established drift; review the source vocabulary."})
            event = _event(column, "categorical-shift", stat, unseen >= .005,
                           f"chi-square p={p:.5g}; unseen fraction={unseen:.4f}")
            min_effect = .01
        event["p_value"] = float(p)
        event["minimum_effect"] = min_effect
        statistical.append(event)
        events.append(event)
    for event, adjusted in zip(statistical, holm_adjust([e["p_value"] for e in statistical])):
        event["adjusted_p_value"] = float(adjusted)
        event["flagged"] = bool(event["flagged"] or (adjusted < alpha and event["score"] >= event["minimum_effect"]))
    flagged = [event for event in events if event["flagged"]]
    return {"overall_score": float(np.mean([event["score"] for event in flagged])) if flagged else 0.0,
            "drifted": bool(flagged), "columns": events, "watches": watches,
            "multivariate_anomaly_rate": multivariate_anomaly_rate(reference, current) if include_multivariate else None,
            "statistical_policy":{"alpha":alpha,"correction":"Holm","numeric_min_ks":.025,
                                  "categorical_min_tv":.01,"unseen_category_min_fraction":.005,"null_delta":.10,
                                  "missingness_tests":missingness_tests,
                                  "missingness_min_effect":.01 if missingness_tests else None,
                                  "closed_category_columns":sorted(allowed_categories)}}


def _event(column, kind, score, flagged, detail):
    return {"column": column, "kind": kind, "score": float(score), "flagged": bool(flagged), "detail": detail}
