import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import ALERT_THRESHOLD, ARTIFACTS, COST_ABSTAIN, COST_FN, COST_FP, LEAKY_COLS, MODEL_VERSION, RANDOM_SEED
from .drift import fit_reference
from .evaluate import (
    apply_calibrator, calibration_metrics, decision_metrics, fit_calibrator, model_metrics, reliability,
)
from .features import FeatureTransformer, validate_start_frame
from .ood import OODDetector, decide

matplotlib.use("Agg")
from matplotlib import pyplot as plt

JUNE = pd.Timestamp("2026-06-01", tz="UTC")
JULY = pd.Timestamp("2026-07-01", tz="UTC")
CALIBRATION_START = pd.Timestamp("2026-05-18", tz="UTC")
CALIBRATION_SELECT = pd.Timestamp("2026-05-25", tz="UTC")
CALIBRATION_METHODS = ("uncalibrated", "sigmoid", "isotonic")
MODEL_GRIDS = {
    "lightgbm": (
        {"num_leaves": 7, "min_child_samples": 80, "n_estimators": 100},
        {"num_leaves": 15, "min_child_samples": 100, "n_estimators": 120},
        {"num_leaves": 23, "min_child_samples": 100, "n_estimators": 150},
    ),
    "xgboost": (
        {"max_depth": 2, "min_child_weight": 25, "n_estimators": 110},
        {"max_depth": 3, "min_child_weight": 25, "n_estimators": 130},
        {"max_depth": 4, "min_child_weight": 30, "n_estimators": 150},
    ),
}


def build_splits(frame, y):
    times = frame["job_start_ts"]
    before = times < JUNE
    june = (times >= JUNE) & (times < JULY)
    tenants = np.array(sorted(frame["tenant_id"].unique()))
    _, held = train_test_split(tenants, test_size=0.2, random_state=RANDOM_SEED)
    held_rows = frame["tenant_id"].isin(held)
    random = train_test_split(frame.index.to_numpy(), test_size=0.2, random_state=RANDOM_SEED, stratify=y)
    return {
        "random": random,
        "time": (frame.index[before], frame.index[june]),
        "tenant_grouped": (frame.index[~held_rows], frame.index[held_rows]),
        "time_and_unseen_tenant": (frame.index[before & ~held_rows], frame.index[june & held_rows]),
    }


def inner_split(frame, y, scheme):
    keep = np.ones(len(frame), dtype=bool)
    if scheme in ("tenant_grouped", "time_and_unseen_tenant"):
        tenants = sorted(frame["tenant_id"].unique())
        _, held = train_test_split(tenants, test_size=0.25, random_state=RANDOM_SEED)
        keep = ~frame["tenant_id"].isin(held).to_numpy()
    if scheme in ("time", "time_and_unseen_tenant"):
        cutoff = frame["job_start_ts"].quantile(0.8).normalize()
        earlier = frame["job_start_ts"].lt(cutoff).to_numpy()
        return frame.index[keep & earlier], frame.index[(~keep if scheme == "time_and_unseen_tenant" else keep) & ~earlier]
    if scheme == "tenant_grouped":
        return frame.index[keep], frame.index[~keep]
    return train_test_split(frame.index.to_numpy(), test_size=0.2, random_state=RANDOM_SEED, stratify=y)


def make_model(name, params=None):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
    common = {"random_state": RANDOM_SEED, "n_jobs": 2, "learning_rate": 0.05}
    if name == "lightgbm":
        return LGBMClassifier(**common, verbosity=-1, deterministic=True, force_col_wise=True, **params)
    if name == "xgboost":
        return XGBClassifier(**common, tree_method="hist", eval_metric="logloss", **params)
    raise ValueError(f"Unknown model: {name}")


def tune(frame, y, scheme, names):
    fit_idx, val_idx = inner_split(frame, y, scheme)
    transformer = FeatureTransformer().fit(frame.loc[fit_idx])
    fit_x = transformer.transform(frame.loc[fit_idx])
    val_x = transformer.transform(frame.loc[val_idx])
    fit_y, val_y = y.loc[fit_idx], y.loc[val_idx]
    results = {}
    for name in names:
        trials = []
        for params in MODEL_GRIDS[name]:
            model = make_model(name, params).fit(fit_x, fit_y)
            score = roc_auc_score(val_y, model.predict_proba(val_x)[:, 1])
            trials.append({"params": params, "inner_roc_auc": float(score)})
        best = max(trials, key=lambda trial: trial["inner_roc_auc"])
        results[name] = {"selected_params": best["params"], "trials": trials}
    return results


def describe_split(frame, train_idx, val_idx):
    train, val = frame.loc[train_idx], frame.loc[val_idx]
    seen = set(train["tenant_id"])
    validation_tenants = set(val["tenant_id"])
    summary = {}
    for name, part in (("train", train), ("validation", val)):
        summary[name] = {
            "rows": len(part),
            "tenants": part["tenant_id"].nunique(),
            "start": part["job_start_ts"].min().isoformat(),
            "end": part["job_start_ts"].max().isoformat(),
        }
    summary["unseen_validation_tenants"] = sorted(validation_tenants - seen)
    return summary


def leakage_experiment(raw, fit_x, val_x, fit_y, val_y, params, clean):
    def add_leaky(matrix):
        leaky = raw.loc[matrix.index, LEAKY_COLS].copy()
        leaky["error_code"] = leaky["error_code"].notna().astype(int)
        return pd.concat([matrix, leaky], axis=1)

    model = make_model("lightgbm", params).fit(add_leaky(fit_x), fit_y)
    return {
        "clean_features": clean,
        "with_leaky_features": model_metrics(val_y, model.predict_proba(add_leaky(val_x))[:, 1]),
        "leaky_columns": LEAKY_COLS,
    }


def evaluate_splits(frame, raw, y, splits):
    evaluations = {}
    leakage = None
    for scheme, (train_idx, val_idx) in splits.items():
        train, val = frame.loc[train_idx], frame.loc[val_idx]
        fit_y, val_y = y.loc[train_idx], y.loc[val_idx]
        tuning = tune(train, fit_y, scheme, MODEL_GRIDS)
        transformer = FeatureTransformer().fit(train)
        fit_x, val_x = transformer.transform(train), transformer.transform(val)
        review = OODDetector().fit(train).predict(val)
        models = {}
        for name in ("dummy", "logistic", *MODEL_GRIDS):
            model = make_model(name, tuning.get(name, {}).get("selected_params")).fit(fit_x, fit_y)
            probabilities = model.predict_proba(val_x)[:, 1]
            models[name] = model_metrics(val_y, probabilities)
            if name == "lightgbm":
                policy = decision_metrics(val_y, decide(probabilities, review))
        evaluations[scheme] = {
            **describe_split(frame, train_idx, val_idx),
            "failure_rate": float(val_y.mean()),
            "models": models,
            "tuning": tuning,
            "lightgbm_ood_policy": policy,
        }
        if scheme == "time":
            leakage = leakage_experiment(raw, fit_x, val_x, fit_y, val_y, tuning["lightgbm"]["selected_params"], models["lightgbm"])
        print(f"{scheme}: {len(val):,} validation rows; LightGBM ROC-AUC {models['lightgbm']['roc_auc']:.4f}", flush=True)
    return evaluations, leakage


def train_calibrated(frame, y, validation_idx):
    ts = frame["job_start_ts"]
    fit_idx = frame.index[ts < CALIBRATION_START]
    first_idx = frame.index[(ts >= CALIBRATION_START) & (ts < CALIBRATION_SELECT)]
    select_idx = frame.index[(ts >= CALIBRATION_SELECT) & (ts < JUNE)]
    cal_idx = first_idx.append(select_idx)
    fit = frame.loc[fit_idx]
    transformer = FeatureTransformer().fit(fit)
    tuning = tune(fit, y.loc[fit_idx], "time", ("lightgbm",))["lightgbm"]
    model = make_model("lightgbm", tuning["selected_params"]).fit(transformer.transform(fit), y.loc[fit_idx])
    cal_raw = model.predict_proba(transformer.transform(frame.loc[cal_idx]))[:, 1]
    first_raw, select_raw = cal_raw[:len(first_idx)], cal_raw[len(first_idx):]
    selection = {}
    fitted = {}
    for method in CALIBRATION_METHODS:
        calibrator = fit_calibrator(method, first_raw, y.loc[first_idx])
        selection[method] = calibration_metrics(y.loc[select_idx], apply_calibrator(method, calibrator, select_raw))
        fitted[method] = fit_calibrator(method, cal_raw, y.loc[cal_idx])
    selected = min(selection, key=lambda method: (selection[method]["brier"], selection[method]["ece"]))

    validation = frame.loc[validation_idx]
    val_y = y.loc[validation_idx]
    val_raw = model.predict_proba(transformer.transform(validation))[:, 1]
    probabilities = {method: apply_calibrator(method, fitted[method], val_raw) for method in CALIBRATION_METHODS}
    detector = OODDetector().fit(fit)
    review = detector.predict(validation)
    results = {
        "booster_fit": describe_split(frame, fit_idx, validation_idx),
        "selection_fit": describe_split(frame, first_idx, select_idx),
        "calibrator_refit_rows": len(cal_idx),
        "selection_metrics": selection,
        "selected_method": selected,
        "june_metrics": {method: model_metrics(val_y, p) for method, p in probabilities.items()},
        "june_ood_policy": decision_metrics(val_y, decide(probabilities[selected], review)),
        "tuning": tuning,
    }
    bundle = {
        "model_version": MODEL_VERSION,
        "transformer": transformer,
        "model": model,
        "calibration_method": selected,
        "calibrator": fitted[selected],
        "ood": detector,
        "drift_reference": fit_reference(frame.loc[ts < JUNE]),
    }
    return bundle, results, probabilities


def save_reliability_plot(y, probabilities, selected, path):
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    for method, p in probabilities.items():
        avg_predicted, observed, _ = reliability(y, p)
        label = f"{method.title()}{' (selected)' if method == selected else ''}"
        ax.plot(avg_predicted, observed, marker="o", label=label)
        hist.hist(p, bins=np.linspace(0, 1, 21), histtype="step", label=label)
    ax.set(ylabel="Observed failure rate", title="June holdout reliability")
    ax.legend()
    ax.grid(alpha=0.2)
    hist.set(xlabel="Predicted failure probability", ylabel="Jobs", xlim=(0, 1))
    hist.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate IMDX failure models.")
    parser.add_argument("--input", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)
    raw = pd.read_csv(args.input)
    frame = validate_start_frame(raw)
    y = raw["failed"]
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("Training labels must include both 0 and 1")
    splits = build_splits(frame, y)
    comparisons, leakage = evaluate_splits(frame, raw, y, splits)
    _, june = splits["time"]
    bundle, calibration, probabilities = train_calibrated(frame, y, june)
    metrics = {
        "model_version": MODEL_VERSION,
        "random_seed": RANDOM_SEED,
        "alert_threshold": ALERT_THRESHOLD,
        "costs": {"false_negative": COST_FN, "false_positive": COST_FP, "review": COST_ABSTAIN},
        "splits": comparisons,
        "leakage_experiment": leakage,
        "calibration": calibration,
    }
    args.artifacts.mkdir(parents=True, exist_ok=True)
    save_reliability_plot(y.loc[june], probabilities, calibration["selected_method"], args.artifacts / "reliability_plot.png")
    joblib.dump(bundle, args.artifacts / "model_bundle.joblib", compress=3)
    (args.artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Selected {calibration['selected_method']} calibration; wrote bundle, metrics and plot to {args.artifacts}")


if __name__ == "__main__":
    main()
