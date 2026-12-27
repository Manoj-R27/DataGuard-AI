# DataGuard AI v2 benchmark card

- Dataset: UCI Adult Census Income, real tabular source; source '?' markers normalized to missing values; missing feature values retained, missing outcomes removed.
- Protocol: fixed 60% reference / 40% disjoint held-out pool. Sample at most 3,000 held-out rows per random seed. One clean batch and 18 labeled injection scenarios per seed. Cross-seed samples may overlap, so no binomial independent-trial confidence statement is made.
- Outputs: observed alert sensitivity, precision, recall, F1, false-positive rate, and counts. Case sensitivity does not guarantee detection of all production failures. Column order alone is not breaking schema drift for this order-agnostic service, though it is an injected scenario.
- Detector: KS with minimum effect, category total variation with pooled chi-square, Holm family-wise correction, explicit schema and null rules. Category novelty threshold is 0.5% mass.
- Isolation Forest: diagnostic rate only, reference-fitted imputation/encoding; no causal interpretation or claim it participates in the benchmark binary alarm.
- Impact estimates: illustrative logistic reference model, trained on a separate split and compared against held-out reference rows. Missing labels or incompatible schemas do not generate invented Brier scores.
- Deployment: single tenant local demo; no real production traffic, model degradation, financial loss, or causality is demonstrated.

## v3 paired comparison

- Missingness: Fisher exact compares two independent binomial counts, with a minimum absolute one-percentage-point effect and Holm correction across all statistical tests. The previous hard 10-percentage-point rule remains. The hard rules and category-novelty heuristic are not covered by the statistical family-wise error guarantee.
- Rare unseen categories below 0.5% are review-only watchlist signals. Optional closed category contracts use owner-supplied allowed values; no category vocabulary is inferred to be complete. Contract violations are excluded from measured statistical sensitivity and tested separately.
- Comparison script: `python -m scripts.compare_drift --trials 12 --extra-controls 20`. Same reference and same batches for both policies, fixed split seed 271, sampling seeds 1000 onward. Reordered columns and unchanged injections are negative controls. Unlike v2's historical benchmark, this comparison doesn't count those as corruptions.
- The 3,000-row batches may overlap across seeds. The Adult dataset and simulator have been used previously for development; no claim of an external untouched dataset, independent-trial confidence intervals, production reliability or real-world causation.
- Tiny numeric changes and extremely rare category disappearance may be indistinguishable from sampling noise. Review signals or data contracts can supplement, but cannot replace credible evaluation. Accuracy is specific to this benchmark's injected cases.

- Observed comparison: 248 cases (199 changed, 49 controls). Overall sensitivity 140/199 → 164/199; subtle 0/55 → 24/55; moderate 68/72 unchanged; obvious 72/72 unchanged. Zero alarms in 32 naturally varying clean controls plus 17 reorder/no-op controls. All 12 subtle null spikes and 12 subtle multi-changes were flagged. The remaining 31 subtle changes were not flagged.
- Verified with Python 3.12, SciPy 1.17.0, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0. Raw per-case decisions in `artifacts/benchmark-v3.json`.
