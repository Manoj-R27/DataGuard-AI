# DataGuard AI

DataGuard AI is a data reliability and drift monitoring service for tabular ML pipelines. It continuously profiles incoming batches, detects schema/null/distribution/category drift, ranks likely causes, estimates downstream model impact, and persists actionable alerts.

## v3: Detect smaller missingness shifts and separate policy violations

- A two-sided Fisher exact test compares missing/present frequencies for every shared column. A statistically significant difference after Holm correction **and** a missing-rate difference of at least one percentage point triggers an alarm; the existing ten-point hard rule remains. Missingness and distribution tests share one correction family.
- Rare unseen categories below the existing 0.5% alarm threshold become **watchlist signals**, not automatic drift alarms. An administrator can optionally declare a genuinely closed categorical vocabulary with `DATAGUARD_CATEGORY_CONTRACT='{"status":["active","inactive"]}'`. Any violation of an explicit contract is a high-priority alarm. By default, no vocabulary is presumed exhaustive.
- High-priority schema, nonfinite-value and category-contract failures cannot be masked by averaging smaller drift scores. The dashboard shows novelty watches separately.
- A paired comparison uses identical sampled held-out batches for both policies, with a new split and seed range. Column reorder and injections that change nothing count as non-breaking negative controls. Contracts are not used to inflate the statistical benchmark. See [benchmark card](BENCHMARK_CARD.md).

```bash
python -m scripts.compare_drift --trials 12 --extra-controls 20
```

**Paired 248-case result** ([raw results](artifacts/benchmark-v3.json)):

| Metric | v2 policy | v3 policy |
|---|---:|---:|
| Overall sensitivity (199 changed batches) | 140/199 (70.4%) | 164/199 (82.4%) |
| Subtle sensitivity (55 changed batches) | 0/55 | 24/55 (43.6%) |
| Moderate sensitivity | 68/72 (94.4%) | 68/72 (94.4%) |
| Obvious sensitivity | 72/72 (100%) | 72/72 (100%) |
| False alarms (32 clean + 17 non-breaking controls) | 0/49 | 0/49 |

All 12 subtle missingness and 12 subtle multi-change cases were detected by v3; the tiny numeric shifts and rare category changes still need better evidence or a declared data contract. These are observed results, not guarantees. The paired split differs from the historical v2 result below, so compare only within this table.

## v2: Historical independent held-out drift benchmark

Source '?' markers are normalized to missing values and retained as natural feature missingness. The historical v1 benchmark used identical copies for clean controls, which did not validate false alarms on naturally varying batches. v2 splits the real UCI Adult rows into disjoint reference and held-out pools. Each seeded trial samples a held-out batch; all six corruption cases at each of three severity levels are injected into that same held-out batch, never the reference. Each trial has one clean control and 18 injected variants. The resulting precision reflects that deliberately enriched corruption mix; it is not an estimate of production alert precision. Per-scenario metrics reuse the same clean controls. Samples may overlap across trials, so repeated seeds are not independent real-world observations.

The statistical detector now applies Holm correction across column-level tests, requires practical effect sizes (KS ≥ 0.025 for numeric and total variation ≥ 0.01 for categorical), pools rare categories for chi-square, and flags unseen-category mass ≥ 0.5%. Schema/type changes and large null-rate changes are explicit rules. The model-based anomaly rate is a separate diagnostic; the benchmark measures batch alarm sensitivity, not Isolation Forest accuracy.

Run the reproducible benchmark:
```bash
python -m scripts.benchmark --trials 10 --policy v2
```

Generated evidence: [artifacts/benchmark-v2.json](artifacts/benchmark-v2.json).

**Verified 10-seed benchmark:** 190 evaluations (180 injected variants and 10 clean controls). The batch alarm detected 59/60 moderate variants (98.3%), 60/60 obvious (100%), and 0/60 subtle. None of the ten held-out clean batches triggered an alarm. Overall sensitivity was 66.1% and F1 was 0.796 across the artificial mixture. Low subtle sensitivity is a documented tradeoff; no claim of universal drift detection or population-level zero false positives is made. The reference and incoming pools are disjoint, but this is still an observational dataset with simulated corruptions. Some subtle scenario changes (e.g. reordered columns) are intentionally non-breaking; sensitivity by injected scenario is not a measure of actual downstream harm. No production false-positive guarantee is implied.

## Architecture

- `src/data_loader.py`: UCI baseline and snapshot loading, with local caching and a clear error if the source is unreachable.
- `src/simulate.py`: labeled synthetic corruption scenarios across three severity tiers. These are demonstrations, not live data.
- `src/profiling.py`: null rate, dtype, cardinality, numeric moments/range, top values.
- `src/drift.py`: KS tests for numeric columns, chi-square tests for categorical columns, schema and null checks.
- `src/multivariate_drift.py`: IsolationForest anomaly scoring across numeric and encoded categorical features.
- `src/evaluation.py`: severity-tiered seeded evaluation (the table above) with per-severity precision/recall/F1/FPR breakdown; backs `GET /evaluation`.
- `src/validation.py`: the same held-out benchmark restricted to obvious severity; backs `GET /validation` and `POST /validation/run`.
- `src/root_cause.py`: intentionally simple rule-based signature matching and score ranking. It is not causal inference.
- `src/impact_estimator.py`: intentionally simple reference logistic model; prediction-rate and Brier shifts are proxies, not production model degradation guarantees.
- `api/`: FastAPI ingest, reports, batch history, alerts, health, and SQLAlchemy persistence.
- `scheduler/jobs.py`: cron-callable synthetic-day producer that calls `/ingest` with multipart upload and API-key auth.
- `dashboard.py`: Streamlit timeline, selected report, root causes, and impact view.

## Run Locally
```

python -m venv .venv

..venv\Scripts\Activate.ps1

pip install -r requirements.txt

Copy-Item .env.example .env

python scripts/fetch_data.py

uvicorn api.main:app --reload

# in another terminal

streamlit run dashboard.py

pytest -q

```
To ingest a snapshot, send it as the `file` multipart upload field with `batch_id` as a query parameter and `X-API-Key`. Missing, unexpected or mistyped columns are recorded as drift rather than discarded. Incompatible reference-model inputs produce an explicit not-estimable impact result. Duplicate IDs return 409. CSV limits are 10 MB, 100,000 rows and 100 columns. Reports are available at `GET /batches/{batch_id}/report`; alerts at `GET /alerts?severity=High`.

Docker Compose passes the shared API key to the API and dashboard. The scheduler is a one-shot Python job rather than a Compose service; run it with `python -m scheduler.jobs` after setting `DATAGUARD_API_URL` and `DATAGUARD_API_KEY`.

## API Reference

| Method | Endpoint                     | Notes                                                               |
| ------ | ----------------------------- | --------------------------------------------------------------------- |
| GET    | `/health`                    | Public health check                                                   |
| POST   | `/ingest?batch_id=...`       | Multipart `file` CSV upload; requires `X-API-Key`                     |
| GET    | `/batches?limit=50&offset=0` | API-key-protected paginated batch history                                        |
| GET    | `/batches/{batch_id}/report` | API-key-protected batch report              |
| GET    | `/alerts?limit=50&offset=0`  | API-key-protected paginated alerts                                               |
| GET    | `/evaluation`                | Severity-tiered precision/recall/F1/FPR evaluation (20 trials/tier); requires `X-API-Key` |
| GET    | `/validation`                | API-key-protected latest evaluation                     |
| POST   | `/validation/run`            | Runs 30 seeded trials per corruption type via `src/validation.py`; requires `X-API-Key` |
| GET    | `/metrics`                   | Public Prometheus operational metrics                                 |

Copy `.env.example` to `.env` and fill in values rather than relying on shell-specific environment setup. `DATAGUARD_API_KEY` configures protected ingestion, batch reports, alerts and evaluation authentication and `LOG_LEVEL` controls application logging; `DATAGUARD_LOG_LEVEL` is retained for scheduler compatibility.

## Design Decisions and Limitations

This project deliberately separates real detection from demonstration data. The Adult dataset is real, but the "daily" failures and treatment-like changes are synthetic and labeled. Root cause is v1 heuristic pattern matching, not causal analysis. Impact is a reference-model proxy, not a claim that every production model will degrade by the same amount. A v2 would use lineage-aware dependency graphs, feature-level historical baselines, real production model/version inputs, robust calibration monitoring, and causal/root-cause analysis tied to upstream systems.

## Skills Demonstrated

Python, FastAPI, Pydantic, SQLAlchemy, SQLite/Postgres, statistical testing, rigorous statistical evaluation methodology, multivariate anomaly detection, data quality, ML monitoring, API authentication, structured logging, operational metrics, scikit-learn, pytest, CI, Docker Compose, scheduled jobs, and Streamlit.

## Known Limitations

- Root-cause ranking is pattern matching, not causal inference.
- Impact estimation uses a held-out Adult reference-model proxy, not real production model telemetry.
- Isolation Forest uses reference-only preprocessing and a bounded content-fingerprint cache. It is a static-baseline diagnostic, not an online detector. Reported anomaly rate is not a verified probability of drift.

## Operational boundaries

Run locally using an API key. Uploaded batch reports are protected, but the demo is single-tenant; production deployment needs role-based access, quotas, external monitoring and a data retention policy. Avoid uploading personal or confidential datasets to a deployed demo.
