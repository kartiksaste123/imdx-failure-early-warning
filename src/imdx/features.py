import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .config import CATEGORY_COLS, KNOWN_AT_START_COLS, NUMERIC_COLS

ENGINEERED = {
    "log1p_size_mb": "file_size",
    "log1p_dest_latency_ms": "destination_latency",
    "chunks_count": "file_size_to_chunk_size",
    "hour_sin": "hour_of_day",
    "hour_cos": "hour_of_day",
    "is_night_window": "hour_of_day",
    "load_pressure": "concurrent_jobs_x_queue_depth",
}
RAW_REASON_NAMES = {"size_mb": "file_size", "dest_latency_ms": "destination_latency"}


def validate_start_frame(frame):
    missing = [col for col in KNOWN_AT_START_COLS if col not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    clean = frame.loc[:, KNOWN_AT_START_COLS].copy()
    for col in ("job_id", *CATEGORY_COLS):
        clean[col] = clean[col].astype("string")
        if clean[col].isna().any() or clean[col].str.strip().eq("").any():
            raise ValueError(f"{col} must be a non-empty string")
    clean["job_start_ts"] = pd.to_datetime(clean["job_start_ts"], utc=True, errors="coerce")
    if clean["job_start_ts"].isna().any():
        raise ValueError("job_start_ts must contain valid timestamps")
    for col in NUMERIC_COLS:
        values = pd.to_numeric(clean[col], errors="coerce").astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"{col} must contain finite numbers")
        if col != "size_mb" and (values % 1 != 0).any():
            raise ValueError(f"{col} must contain integers")
        clean[col] = values
    for col, upper in (("hour_of_day", 23), ("day_of_week", 6), ("quota_warning", 1)):
        if not clean[col].between(0, upper).all():
            raise ValueError(f"{col} must be between 0 and {upper}")
    return clean


class FeatureTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.categories_ = {col: tuple(sorted(X[col].unique())) for col in CATEGORY_COLS}
        self.feature_names_ = [
            *NUMERIC_COLS, *ENGINEERED,
            *(f"{col}__{i}" for col, values in self.categories_.items() for i in range(len(values))),
        ]
        self.reason_names_ = [
            *(RAW_REASON_NAMES.get(col, col) for col in NUMERIC_COLS),
            *ENGINEERED.values(),
            *(col for col, values in self.categories_.items() for _ in values),
        ]
        return self

    def transform(self, X):
        check_is_fitted(self, "categories_")
        out = X.loc[:, list(NUMERIC_COLS)].copy()
        size = out["size_mb"].clip(lower=0)
        chunk = out["chunk_size_mb"]
        angle = 2 * np.pi * out["hour_of_day"] / 24
        out["log1p_size_mb"] = np.log1p(size)
        out["log1p_dest_latency_ms"] = np.log1p(out["dest_latency_ms"].clip(lower=0))
        out["chunks_count"] = size / chunk.where(chunk > 0, 1)
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        out["is_night_window"] = out["hour_of_day"].between(2, 4).astype(float)
        out["load_pressure"] = out["concurrent_jobs"] * out["queue_depth"]
        indicators = {}
        for col, values in self.categories_.items():
            codes = pd.Categorical(X[col], categories=values).codes
            for index in range(len(values)):
                indicators[f"{col}__{index}"] = codes == index
        return pd.concat([out, pd.DataFrame(indicators, index=X.index)], axis=1).astype(float)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_")
        return np.asarray(self.feature_names_)
