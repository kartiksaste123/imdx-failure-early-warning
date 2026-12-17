import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src.imdx.config import ALERT_THRESHOLD, KNOWN_AT_START_COLS, LEAKY_COLS
from src.imdx.drift import compare_batch, fit_reference
from src.imdx.evaluate import decision_metrics, fit_calibrator, apply_calibrator
from src.imdx.explain import top_reasons
from src.imdx.features import FeatureTransformer, validate_start_frame
from src.imdx.ood import OODDetector, decide
from src.imdx.predict import predict_frame
from src.imdx.train import build_splits


@pytest.fixture
def jobs():
    return pd.read_csv("data/train.csv", nrows=512)


def test_feature_schema_ignores_leakage_and_does_not_learn_new_values(jobs):
    train = validate_start_frame(jobs)
    transformer = FeatureTransformer().fit(train)
    future = jobs.iloc[:1].assign(tenant_id="unseen", file_type="new.extension")
    clean = validate_start_frame(future)
    matrix = transformer.transform(clean)
    assert list(matrix) == list(transformer.get_feature_names_out())
    assert not set(LEAKY_COLS + ["job_id", "failed", "job_start_ts"]) & set(matrix)
    assert matrix.filter(regex="^(tenant_id|file_type)__").to_numpy().sum() == 0
    assert matrix["chunks_count"].iloc[0] == pytest.approx(clean["size_mb"].iloc[0] / clean["chunk_size_mb"].iloc[0])
    assert matrix["load_pressure"].iloc[0] == clean["concurrent_jobs"].iloc[0] * clean["queue_depth"].iloc[0]
    assert transformer.transform(clean.iloc[:0]).shape == (0, len(matrix.columns))


@pytest.mark.parametrize("field,value", [
    ("tenant_id", "brand_new"),
    ("file_type", "rare"),
    ("protocol", "rare"),
    ("source", "rare"),
    ("region", "rare"),
    ("size_mb", 1_000_000),
    ("size_mb", -1),
    ("dest_latency_ms", 1_000_000),
    ("dest_latency_ms", -1),
    ("concurrent_jobs", -1),
    ("queue_depth", -1),
    ("chunk_size_mb", 0),
])
def test_ood_flags(jobs, field, value):
    fit = validate_start_frame(jobs)
    detector = OODDetector().fit(fit)
    example = fit.iloc[:1]
    assert not detector.predict(example).item()
    assert detector.predict(example.assign(**{field: value})).item()


@pytest.mark.parametrize("column,value", [
    ("job_start_ts", "invalid"),
    ("size_mb", np.inf),
    ("hour_of_day", 24),
    ("quota_warning", 0.5),
    ("tenant_id", ""),
])
def test_invalid_schema_values(jobs, column, value):
    with pytest.raises(ValueError, match=column):
        validate_start_frame(jobs.assign(**{column: value}))


def test_policy_threshold_and_cost():
    decisions = decide([ALERT_THRESHOLD - 0.00001, ALERT_THRESHOLD, 0.9], [False, False, True])
    assert decisions.tolist() == [0, 1, -1]
    result = decision_metrics([1, 0, 0], decisions)
    assert result["expected_cost_per_job"] == pytest.approx((20 + 2 + 4) / 3)
    assert result["abstain_share"] == pytest.approx(1 / 3)


def test_split_boundaries():
    frame = pd.read_csv("data/train.csv", usecols=["job_start_ts", "tenant_id", "failed"])
    frame["job_start_ts"] = pd.to_datetime(frame["job_start_ts"], utc=True)
    splits = build_splits(frame, frame["failed"])
    assert len(splits["random"][1]) == 8000
    for scheme, (fit, val) in splits.items():
        assert not set(fit) & set(val)
        if "time" in scheme:
            assert frame.loc[fit, "job_start_ts"].max() < frame.loc[val, "job_start_ts"].min()
        if "tenant" in scheme:
            train_tenants = set(frame.loc[fit, "tenant_id"])
            val_tenants = set(frame.loc[val, "tenant_id"])
            assert len(train_tenants) == 48
            assert len(val_tenants) == 12
            assert not train_tenants & val_tenants


def test_batch_prediction_and_tree_contributions(jobs):
    frame = validate_start_frame(jobs)
    feature = FeatureTransformer().fit(frame)
    matrix = feature.transform(frame)
    model = LGBMClassifier(n_estimators=10, verbosity=-1, n_jobs=2).fit(matrix, jobs["failed"])
    bundle = {
        "model": model, "transformer": feature, "ood": OODDetector().fit(frame),
        "calibration_method": "uncalibrated", "calibrator": None,
    }
    batch = jobs.iloc[:2].assign(job_start_ts="2026-07-10 03:00:00")
    batch.loc[batch.index[1], "tenant_id"] = "brand_new"
    result = predict_frame(batch, bundle, include_reasons=True)
    assert result["p_fail"].between(0, 1).all()
    assert result["decision"].iloc[1] == -1
    assert all(len(reasons) == 3 for reasons in result["reasons"])
    shap = model.booster_.predict(matrix.head(1), pred_contrib=True, num_threads=2)
    reasons = top_reasons(model, matrix.head(1), feature.reason_names_, top_k=100)[0]
    assert sum(x["contribution"] for x in reasons) == pytest.approx(shap[0, :-1].sum())
    assert predict_frame(batch.iloc[:0], bundle).empty
    with pytest.raises(ValueError, match="Missing required columns: protocol"):
        predict_frame(batch.drop(columns="protocol"), bundle)


@pytest.mark.parametrize("method", ["uncalibrated", "sigmoid", "isotonic"])
def test_calibration_preserves_probability_bounds(method):
    predicted = np.array([0.14, 0.19, 0.29, 0.51, 0.63, 0.81])
    calibrator = fit_calibrator(method, predicted, [0, 0, 1, 0, 1, 1])
    result = apply_calibrator(method, calibrator, predicted)
    assert np.all((result >= 0) & (result <= 1))
    assert np.all(np.diff(result) >= 0)


def test_drift_normal_unseen_and_empty(jobs):
    train = validate_start_frame(jobs)
    reference = fit_reference(train)
    control = compare_batch(reference, train)
    assert control["flagged_features"] == []
    assert control["numeric"]["size_mb"]["ks_p_value"] == pytest.approx(1)
    result = compare_batch(reference, train.assign(size_mb=1_000_000, tenant_id="new"))
    assert result["numeric"]["size_mb"]["level"] == "significant"
    assert result["categorical"]["tenant_id"]["unseen_categories"] == {"new": len(train)}
    assert result["categorical"]["tenant_id"]["tvd"] == pytest.approx(1)
    with pytest.raises(ValueError, match="at least one row"):
        compare_batch(reference, pd.DataFrame(columns=KNOWN_AT_START_COLS))
