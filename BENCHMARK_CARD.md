# DataGuard AI v2 benchmark card

- Dataset: UCI Adult Census Income, real tabular source; source '?' markers normalized to missing values; missing feature values retained, missing outcomes removed.
- Protocol: fixed 60% reference / 40% disjoint held-out pool. Sample at most 3,000 held-out rows per random seed. One clean batch and 18 labeled injection scenarios per seed. Cross-seed samples may overlap, so no binomial independent-trial confidence statement is made.
- Outputs: observed alert sensitivity, precision, recall, F1, false-positive rate, and counts. Case sensitivity does not guarantee detection of all production failures. Column order alone is not breaking schema drift for this order-agnostic service, though it is an injected scenario.
- Detector: KS with minimum effect, category total variation with pooled chi-square, Holm family-wise correction, explicit schema and null rules. Category novelty threshold is 0.5% mass.
- Isolation Forest: diagnostic rate only, reference-fitted imputation/encoding; no causal interpretation or claim it participates in the benchmark binary alarm.
- Impact estimates: illustrative logistic reference model, trained on a separate split and compared against held-out reference rows. Missing labels or incompatible schemas do not generate invented Brier scores.
- Deployment: single tenant local demo; no real production traffic, model degradation, financial loss, or causality is demonstrated.
