import numpy as np
import pandas as pd

from .config import ALERT_THRESHOLD, CATEGORY_COLS


class OODDetector:
    def fit(self, frame):
        self.seen_ = {col: frozenset(frame[col]) for col in CATEGORY_COLS}
        self.upper_ = {
            col: float(1.5 * frame[col].quantile(0.999))
            for col in ("size_mb", "dest_latency_ms")
        }
        return self

    def violations(self, frame):
        flags = {col: ~frame[col].isin(seen) for col, seen in self.seen_.items()}
        for col, upper in self.upper_.items():
            flags[col] = ~frame[col].between(0, upper)
        for col in ("concurrent_jobs", "queue_depth"):
            flags[col] = frame[col] < 0
        flags["chunk_size_mb"] = frame["chunk_size_mb"] <= 0
        return pd.DataFrame(flags, index=frame.index)

    def predict(self, frame):
        return self.violations(frame).any(axis=1).to_numpy()


def decide(probabilities, review=None):
    decisions = (np.asarray(probabilities) >= ALERT_THRESHOLD).astype(np.int8)
    if review is not None:
        decisions[np.asarray(review, dtype=bool)] = -1
    return decisions
