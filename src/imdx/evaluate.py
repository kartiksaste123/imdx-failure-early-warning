import numpy as np
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .config import COST_ABSTAIN, COST_FN, COST_FP, RANDOM_SEED
from .ood import decide


def reliability(y, probabilities, bins=10):
    y = np.asarray(y)
    probabilities = np.asarray(probabilities)
    which = np.minimum((probabilities * bins).astype(int), bins - 1)
    counts = np.bincount(which, minlength=bins)
    valid = counts > 0
    avg_prob = np.bincount(which, weights=probabilities, minlength=bins)[valid] / counts[valid]
    avg_obs = np.bincount(which, weights=y, minlength=bins)[valid] / counts[valid]
    return avg_prob, avg_obs, counts[valid]


def calibration_metrics(y, probabilities):
    avg_prob, avg_obs, counts = reliability(y, probabilities)
    return {
        "brier": float(brier_score_loss(y, probabilities)),
        "ece": float(np.average(np.abs(avg_prob - avg_obs), weights=counts)),
    }


def decision_metrics(y, decisions):
    y = np.asarray(y)
    missed = int(((y == 1) & (decisions == 0)).sum())
    alarms = int(((y == 0) & (decisions == 1)).sum())
    reviewed = int((decisions == -1).sum())
    return {
        "expected_cost_per_job": (COST_FN * missed + COST_FP * alarms + COST_ABSTAIN * reviewed) / len(y),
        "abstain_share": reviewed / len(y),
        "false_negatives": missed,
        "false_positives": alarms,
        "reviews": reviewed,
    }


def model_metrics(y, probabilities):
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)) if np.unique(y).size == 2 else None,
        "pr_auc_average_precision": float(average_precision_score(y, probabilities)),
        **calibration_metrics(y, probabilities),
        **decision_metrics(y, decide(probabilities)),
    }


def _log_odds(probabilities):
    return logit(np.clip(probabilities, 1e-8, 1 - 1e-8)).reshape(-1, 1)


def fit_calibrator(method, probabilities, y):
    if method == "sigmoid":
        return LogisticRegression(C=1e6, random_state=RANDOM_SEED).fit(_log_odds(probabilities), y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(probabilities, y)
    if method == "uncalibrated":
        return None
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(method, calibrator, probabilities):
    if method == "sigmoid":
        return calibrator.predict_proba(_log_odds(probabilities))[:, 1]
    if method == "isotonic":
        return calibrator.predict(probabilities)
    if method == "uncalibrated":
        return probabilities
    raise ValueError(f"Unknown calibration method: {method}")
