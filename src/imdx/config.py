from pathlib import Path

RANDOM_SEED = 42
MODEL_VERSION = "1.0.0"
KNOWN_AT_START_COLS = [
    "job_id", "tenant_id", "file_type", "size_mb", "protocol", "source", "region",
    "job_start_ts", "hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth",
    "dest_latency_ms", "chunk_size_mb", "quota_warning",
]
LEAKY_COLS = ["actual_duration_s", "retry_count", "partial_bytes_transferred", "error_code"]
COST_FN = 20.0
COST_FP = 2.0
COST_ABSTAIN = 4.0
ALERT_THRESHOLD = 2.0 / 22.0

CATEGORY_COLS = ("file_type", "protocol", "source", "region", "tenant_id")
NUMERIC_COLS = (
    "size_mb", "hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth",
    "dest_latency_ms", "chunk_size_mb", "quota_warning",
)
ARTIFACTS = Path("artifacts")
BUNDLE_PATH = ARTIFACTS / "model_bundle.joblib"
