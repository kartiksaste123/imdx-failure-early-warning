# IMDX Failure Early Warning

Predict the risk of a file transfer failing using only information available at job start. The model alerts when the estimated failure probability is at least `1/11`; an unseen tenant, unseen category, or out-of-range input can override that decision with human review. See [decisions.md](decisions.md) for evaluation, calibration, drift, and limitations.

## Quickstart

From the repository root with Python 3.10 and Make:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make run
make test
make serve
```

- `make run` trains from `data/train.csv` and writes the bundle, metrics and reliability plot under `artifacts/`.
- `make predict INPUT=future.csv OUTPUT=pred.csv` uses the bundled model and writes `job_id,p_fail,decision` in input order. Decisions are `1` (alert), `0` (ok), and `-1` (review). Use the 15 job-start columns in the [data dictionary](data/data_dictionary.md).
- `make drift` regenerates the June weekly report. For a different batch, run `python drift_report.py --reference artifacts/model_bundle.joblib --batch new.csv --output drift.json`; add `--by-week` for Monday-start UTC weeks.
- `make serve` defaults to port 8000. To override settings, copy `.env.example` to `.env` and export its values (for example, `set -a; . ./.env; set +a`). Load only model bundles you trust: joblib uses pickle.

### Docker and Render

```sh
docker build -t imdx-early-warning .
docker run --rm -p 8000:8000 imdx-early-warning
curl http://localhost:8000/health
```

The image uses the checked-in bundle when available and trains during the build if it is absent. [render.yaml](render.yaml) configures a Render Docker service with `/health` as the health check.

**Live API:** [imdx-failure-early-warning-ioml.onrender.com](https://imdx-failure-early-warning-ioml.onrender.com) · [OpenAPI docs](https://imdx-failure-early-warning-ioml.onrender.com/docs)

Live verification on Render Starter: health and valid prediction returned HTTP 200, an unseen tenant returned `review`, and an invalid hour returned HTTP 422. The batch endpoint returned **1,000 predictions in 0.453 seconds** over public HTTPS (one measured request).

## API

Interactive OpenAPI documentation is available at `/docs` on the running service.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | — | `{"status":"ok","model_version":"1.0.0"}` |
| `POST /predict` | One job object | `p_fail`, `decision`, `reasons`, `model_version` |
| `POST /predict/batch` | `{"jobs":[...]}` | `predictions` in input order, `count`, `model_version` |

```sh
curl -s http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "tenant_id": "tenant_041", "file_type": "parquet", "size_mb": 3.29,
    "protocol": "sftp", "source": "upload", "region": "eu-west-1",
    "job_start_ts": "2026-07-07T23:57:00Z", "hour_of_day": 23, "day_of_week": 1,
    "concurrent_jobs": 17, "queue_depth": 22, "dest_latency_ms": 66,
    "chunk_size_mb": 4, "quota_warning": 0
  }'
```

`job_id` is optional for HTTP requests. The API accepts a date and time in ISO format (timestamps without an offset are interpreted as UTC). Numeric strings, invalid ranges, missing required fields and extra fields return HTTP 422. A valid unseen category or a size or latency above the learned range returns HTTP 200 with `decision: "review"`. An empty batch returns an empty list.

Each prediction includes the top three grouped TreeSHAP contributions in **raw model log-odds**, not probability points or causal effects. Review responses append one entry per trigger, tagged `ood_unseen_value` or `ood_above_training_limit`. Their contribution is `0.0` because they explain the review policy, not the model score. For review rows, `p_fail` is returned for context but is not validated for that out-of-distribution population.
