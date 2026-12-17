import numpy as np
from scipy.stats import ks_2samp

from .config import CATEGORY_COLS, NUMERIC_COLS


def fit_reference(frame):
    numeric = {}
    for col in NUMERIC_COLS:
        values = np.sort(frame[col].to_numpy(dtype=float))
        cuts = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        bins = np.r_[-np.inf, cuts, np.inf]
        numeric[col] = {"values": values, "bins": bins, "counts": np.histogram(values, bins)[0]}
    return {
        "rows": len(frame),
        "start": frame["job_start_ts"].min().isoformat(),
        "end": frame["job_start_ts"].max().isoformat(),
        "numeric": numeric,
        "categorical": {col: frame[col].value_counts().to_dict() for col in CATEGORY_COLS},
    }


def compare_batch(reference, batch):
    if batch.empty:
        raise ValueError("Drift batch must contain at least one row")
    numeric = {}
    for col, spec in reference["numeric"].items():
        counts = np.histogram(batch[col], spec["bins"])[0]
        eps = 1e-6
        expected = np.maximum(spec["counts"] / reference["rows"], eps)
        observed = np.maximum(counts / len(batch), eps)
        expected /= expected.sum()
        observed /= observed.sum()
        psi = float(((observed - expected) * np.log(observed / expected)).sum())
        ks = ks_2samp(spec["values"], batch[col])
        level = "significant" if psi >= 0.2 else "moderate" if psi >= 0.1 else "none"
        numeric[col] = {
            "psi": psi,
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "level": level,
            "flagged": level != "none",
        }
    categorical = {}
    for col, counts in reference["categorical"].items():
        observed = batch[col].value_counts().to_dict()
        unseen = {category: int(observed[category]) for category in sorted(observed.keys() - counts.keys())}
        tvd = sum(
            abs(counts.get(category, 0) / reference["rows"] - observed.get(category, 0) / len(batch))
            for category in sorted(counts.keys() | observed.keys())
        ) / 2
        categorical[col] = {
            "tvd": tvd,
            "unseen_categories": unseen,
            "unseen_category_count": len(unseen),
            "unseen_rows": sum(unseen.values()),
            "flagged": tvd >= 0.1 or bool(unseen),
        }
    return {
        "rows": len(batch),
        "numeric": numeric,
        "categorical": categorical,
        "flagged_features": [col for col, result in (numeric | categorical).items() if result["flagged"]],
    }
