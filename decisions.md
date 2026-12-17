# IMDX model decisions

## Q1. What did you exclude, and which leak was least obvious?

| Column | Why it is excluded |
|---|---|
| `actual_duration_s` | Elapsed duration is known only after the transfer ends. |
| `retry_count` | The job's retries happen after the warning must be issued. |
| `partial_bytes_transferred` | The number of bytes actually transferred is an outcome, not a job-start input. |
| `error_code` | The error is populated only after a failure; presence alone matches every training label. |

The least obvious was `partial_bytes_transferred`: its raw single-column AUC was **0.4026**, but dividing by the declared size in bytes (`size_mb × 2²⁰`) separated every job here. Successful jobs transferred the declared amount within rounding tolerance; the largest failed ratio was **0.899962**. This is a leakage check, not a usable feature. `failed` is the target, not a feature. We also excluded `job_id` from modeling (an identifier ordered by file row, not by time) and omitted absolute timestamp from the model; timestamps define splits, and their UTC hour and weekday are available at job start.

| Same Jan–May fit / June holdout, LightGBM | ROC-AUC | PR-AUC (AP) | Cost/job |
|---|---:|---:|---:|
| Clean inputs | 0.62644 | 0.28694 | 1.60077 |
| Four post-job columns included | 1.00000 | 1.00000 | 0.00000 |

The leaky result is unattainable at job start. Only clean inputs reach the prediction path.

## Q2. How much did random splitting flatter the model?

| Split | Validation jobs | LightGBM ROC-AUC | PR-AUC (AP) |
|---|---:|---:|---:|
| Stratified random 80/20 | 8,000 | 0.63580 | 0.30645 |
| Jan–May fit → June | 6,743 | 0.62644 | 0.28694 |
| 48 fitting tenants → 12 disjoint tenants | 7,910 | 0.62059 | 0.29944 |
| Jan–May, 48 tenants → June, 12 disjoint tenants | 1,332 | 0.63694 | 0.31345 |

Random splitting was **0.00936 ROC-AUC** above the chronological split and **0.01521** above the tenant holdout. It mixes earlier and later dates and shares tenants, so it does not represent either prospective test. It did **not** exceed the combined holdout; that smaller holdout has a different composition. These are empirical differences, not evidence that one factor caused every performance change. Every fold learns preprocessing from its own training rows; boosting hyperparameters are chosen on an inner split without the outer validation rows.

### Model comparison

These are uncalibrated model comparisons using the fixed alert threshold, before applying OOD review. PR-AUC is average precision; ECE uses 10 equal-width bins.

| Holdout | Model | ROC-AUC | PR-AUC (AP) | Brier | ECE | Cost/job |
|---|---|---:|---:|---:|---:|---:|
| June | Dummy (training failure rate) | 0.50000 | 0.19828 | 0.15902 | 0.00745 | 1.60344 |
| June | Logistic regression | 0.61204 | 0.28363 | 0.15475 | 0.00664 | 1.60136 |
| June | Tuned LightGBM | 0.62644 | 0.28694 | 0.15381 | 0.00792 | 1.60077 |
| June | Tuned XGBoost | 0.62543 | 0.28875 | 0.15382 | 0.01105 | 1.60344 |
| Unseen tenants | Dummy (training failure rate) | 0.50000 | 0.21201 | 0.16715 | 0.00939 | 1.57598 |
| Unseen tenants | Logistic regression | 0.60136 | 0.28849 | 0.16346 | 0.01355 | 1.57219 |
| Unseen tenants | Tuned LightGBM | 0.62059 | 0.29944 | 0.16194 | 0.01246 | 1.57598 |
| Unseen tenants | Tuned XGBoost | 0.62234 | 0.29996 | 0.16202 | 0.01389 | 1.57598 |

LightGBM was chosen for the serving candidate: best June ROC-AUC, Brier, and fixed-threshold cost among the four, with native exact TreeSHAP. The June cost gain over dummy is only **0.00267 per job** despite improved ranking. Many scores are already above the low cost-based threshold.

### Calibration

The serving booster was trained through May 17 (30,242 jobs). Calibration candidates fit on May 18–24 (1,495 jobs) and were selected on May 25–31 (1,520 jobs), by Brier first and ECE as a tiebreaker. Fitted alternatives were then refit on all 3,015 calibration rows for the June comparison. June did not select the method.

| Method | Selection Brier | Selection ECE | June Brier | June ECE | June cost/job |
|---|---:|---:|---:|---:|---:|
| Uncalibrated (selected) | 0.15682 | 0.01773 | 0.15383 | 0.00802 | 1.60344 |
| Sigmoid / Platt | 0.15764 | 0.02499 | 0.15396 | 0.01522 | 1.60344 |
| Isotonic | 0.15757 | 0.02917 | 0.15445 | 0.02125 | 1.63666 |

Neither calibration transform improved the held-out Brier or ECE; the serving bundle keeps the raw probabilities. The plot compares all three methods on untouched June jobs, with their probability histograms.

![Reliability Plot](artifacts/reliability_plot.png)

## Q3. Where does the alert threshold come from?

For failure probability `p`, assume zero cost for correct decisions. The expected cost of **ok** is `20p`; **alert** is `2(1 − p)`. Alert when `2(1 − p) ≤ 20p`, so `p ≥ 2/22 = 1/11 ≈ 0.0909`. Doubling false-alarm cost gives `4(1 − p) ≤ 20p`, so `p ≥ 4/24 = 1/6 ≈ 0.1667`. The threshold is derived, not tuned on the holdout.

Review costs 4 regardless of the outcome. Under the original cost matrix it cannot beat alert on a trusted probability: alert costs at most 2. Review is an explicit safeguard for inputs on which the probability may not be trustworthy, not an expected-cost minimum on in-distribution data.

## Q4. When does the system abstain?

Review if the tenant or a category (`file_type`, `protocol`, `source`, `region`) was unseen during fitting; if size or destination latency is above 1.5 × the respective training p99.9; or if numerical values violate the detector's lower bounds (negative size, latency, job count or queue depth; non-positive chunk size). The HTTP API rejects those invalid lower-bound inputs with 422 before inference, whereas a structurally valid but unfamiliar value triggers review. Review retains the three model contributions and identifies the policy triggers separately.

On June, the **saved model** reviewed **5 of 6,743 jobs (0.07415%)**. It had 0 misses and 5,403 false alarms under the review policy, costing **1.60552/job**, vs. **1.60344/job** without review. This keeps review workload low on a known-tenant holdout. On the unseen-only grouped and combined folds, the policy reviewed **all 7,910 and all 1,332 jobs**, respectively, costing **4.00000/job**. Grouped-fold probability metrics measure ranking without that override. We did not establish that review is cost-effective at scale for new tenants; monitor review capacity and separately validate any future relaxation of the rule.

## Q5. What future change would hurt most, and how would you notice?

A change in the relationship between inputs and failures would be most concerning: for example, an endpoint or protocol changes behavior at the same reported latency, making prior probabilities too low with no obvious feature shift. Monitor review and alert rates immediately, then compare failure prevalence, Brier/reliability, missed failures and realized cost by tenant, protocol and week once labels arrive. For input drift, track PSI and KS for numeric fields and TVD and unseen values for categoricals and tenants.

The January–May reference contained **33,257** rows. On **6,743** June jobs, no feature crossed a flag threshold and none had unseen categories. The highest overall PSI was **0.00925** for weekday, whose KS p-value was **3.02 × 10⁻⁹**; the small effect and calendar composition are more useful here than statistical significance alone. The highest overall TVD was **0.03294** for tenant. No complete June week flagged. The June 29 week contains only Monday–Tuesday (430 jobs): weekday PSI **9.46614** reflects this partial window; tenant TVD was **0.17600** with no unseen tenants. Compare matching calendar windows before escalating that tenant-mix change. No unlabeled drift test can detect all conditional changes.

## Q6. What can't this dataset tell us?

It cannot show performance after June or on genuine new tenants; held-out historical tenants are a proxy. It cannot show if an alert or human review prevents failures, whether review capacity is sufficient, or whether the supplied costs reflect actual operations. It does not contain every job-start signal or intervention, and association or TreeSHAP contribution is not causation. Finally, the clean model cannot tell which failure mechanism will occur: the outcome-only error codes aren't usable at job start.

## AI log

AI assistance covered the PDF read, data audit, model and policy implementation, and API/testing.

| Catch | Evidence and correction |
|---|---|
| A marginal-AUC check alone was an incomplete way to audit transferred bytes. | The raw score was 0.4026. Normalizing by declared bytes exposed perfect separation; removed the raw column and prohibited engineered derivatives in serving. |
| Pydantic rejection alone was insufficient for every HTTP 422: an overflowing JSON number can be parsed as infinity and echoed in the default validation response. | Added a regression using `1e999` and a validation error handler that returns location, message and type without echoing invalid raw input. |
| The first Uvicorn command passed the example's `LOG_LEVEL=INFO` straight through. | Uvicorn rejected the uppercase value. Both launch commands now normalize it to lowercase. |

## Requirements

| Assignment item | Status | Evidence |
|---|---|---|
| 1. Leakage audit, exclusions and leaky experiment | Done | Q1; `src/imdx/train.py`; `artifacts/metrics.json` |
| 2. Temporal/grouped validation and random comparison | Done | Q2; four splits in `artifacts/metrics.json` |
| 3. Trivial, tuned boosting and another model; AUC and cost | Done | Four-model table; `src/imdx/train.py` |
| 4. Calibration, Brier, ECE and reliability plot | Done | Calibration table; `artifacts/reliability_plot.png` |
| 5. Cost threshold and OOD review | Done | Q3–Q4; `src/imdx/config.py`, `src/imdx/ood.py` |
| 6. Unlabeled drift and validation weeks | Done | Q5; `drift_report.py`, `artifacts/drift_report.json`, `make drift` |
| 7. Top three real contributions | Done | `src/imdx/explain.py`; exact TreeSHAP with separate review triggers |
| 8. Single/batch API, HTTP 422, 1,000 rows under 2 seconds, public URL | Verified live | `src/imdx/api.py`, `tests/test_api.py`, `render.yaml`; [public API](https://imdx-failure-early-warning-ioml.onrender.com) returned 1,000 predictions in **0.453 s** |
| 9. Hidden future CSV contract | Local stand-in tested | `make predict INPUT=... OUTPUT=...`; July-dated rows including unseen values. Hidden test not available. |
| Python, fixed seeds, reproducible clean setup and retraining | Done locally | `requirements.txt`; seed 42; `make run` |
| Docker, environment example and Makefile | Included | `Dockerfile`, `.env.example`, `Makefile` |
| Decisions, results, plot, requirements, stand-ins and AI log | Included | This file and `artifacts/` |

## Live API verification

Render Starter deployed GitHub `main` at `5d6599c` to [the public API](https://imdx-failure-early-warning-ioml.onrender.com). The following checks were run over HTTPS on 17 December 2026:

| Check | Live result |
|---|---|
| `GET /health` | HTTP 200; `status: "ok"`, `model_version: "1.0.0"` |
| `POST /predict`, valid job | HTTP 200; `alert`, `p_fail ≈ 0.25109`, three model contributions |
| `POST /predict`, unseen tenant | HTTP 200; `review`, three model contributions plus the `tenant_id` OOD trigger |
| `POST /predict`, invalid hour (24) | HTTP 422; validation error on `hour_of_day` |
| `POST /predict/batch`, first 1,000 real rows from `data/train.csv` | HTTP 200; 1,000 predictions in **0.453 s** |

## Stand-ins and assumptions

| Item | Stand-in or limitation |
|---|---|
| Future traffic | June holdout and a local July-dated input slice stand in for the hidden file; hidden outcomes and post-June drift are not known. |
| New tenants | Hold out 12 supplied tenants; the API test injects an unseen tenant, and the CLI stand-in injects an unseen tenant and protocol. None estimates real onboarding volume. |
| Public latency and deployment | The public Render Starter deployment was verified. The 0.453 s measurement is one end-to-end HTTPS request after earlier endpoint checks on the same client, not a cold-start, concurrency, or sustained-capacity result. The rows are supplied training data replayed as job-start inputs, not production traffic. |
| Timing and input semantics | Naive timestamps are UTC, consistent with the dictionary; hour and weekday are supplied features. PSI and TVD thresholds are practical reporting defaults, not proof of harmful drift. |
| Human review | A fixed cost of 4 is assumed with no operator-capacity model. Do not conflate review policy with model confidence or claim an intervention effect. |
| Submission | The Google Form has not been submitted. |
