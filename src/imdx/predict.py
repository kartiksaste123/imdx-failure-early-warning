import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import BUNDLE_PATH, CATEGORY_COLS
from .evaluate import apply_calibrator
from .explain import top_reasons
from .features import validate_start_frame
from .ood import decide


def read_job_csv(path):
    string_cols = dict.fromkeys(("job_id", *CATEGORY_COLS), "string")
    return pd.read_csv(path, dtype=string_cols, keep_default_na=False)


def predict_frame(frame, bundle, *, include_reasons=False):
    clean = validate_start_frame(frame)
    if clean.empty:
        result = pd.DataFrame({"job_id": clean["job_id"], "p_fail": float("nan"), "decision": pd.Series(dtype="int8")})
        if include_reasons:
            result["reasons"] = pd.Series(dtype=object)
            result["ood_features"] = pd.Series(dtype=object)
        return result
    transformer = bundle["transformer"]
    model = bundle["model"]
    matrix = transformer.transform(clean)
    raw = model.predict_proba(matrix)[:, 1]
    probabilities = apply_calibrator(bundle["calibration_method"], bundle["calibrator"], raw)
    violations = bundle["ood"].violations(clean)
    result = pd.DataFrame({
        "job_id": clean["job_id"],
        "p_fail": probabilities,
        "decision": decide(probabilities, violations.any(axis=1).to_numpy()),
    })
    if include_reasons:
        result["reasons"] = top_reasons(model, matrix, transformer.reason_names_)
        columns = violations.columns
        result["ood_features"] = [columns[flags].tolist() for flags in violations.to_numpy()]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict IMDX job failures from a job-start CSV.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=BUNDLE_PATH)
    args = parser.parse_args(argv)
    try:
        result = predict_frame(read_job_csv(args.input), joblib.load(args.bundle))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
