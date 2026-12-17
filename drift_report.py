import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.imdx.drift import compare_batch
from src.imdx.features import validate_start_frame
from src.imdx.predict import read_job_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare an unlabeled IMDX CSV to the training reference.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--month", metavar="YYYY-MM", help="Limit the batch to one UTC calendar month.")
    parser.add_argument("--by-week", action="store_true", help="Also report each Monday-start UTC week.")
    args = parser.parse_args(argv)
    try:
        reference = joblib.load(args.reference)["drift_reference"]
        batch = validate_start_frame(read_job_csv(args.batch))
        if args.month:
            batch = batch.loc[batch["job_start_ts"].dt.strftime("%Y-%m") == args.month]
        report = {
            "reference": {key: reference[key] for key in ("rows", "start", "end")},
            "overall": compare_batch(reference, batch),
        }
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.by_week:
        ts = batch["job_start_ts"]
        monday = ts.dt.normalize() - pd.to_timedelta(ts.dt.dayofweek, unit="D")
        report["weeks"] = {
            day.date().isoformat(): compare_batch(reference, rows)
            for day, rows in batch.groupby(monday)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote drift report for {len(batch):,} jobs to {args.output}")


if __name__ == "__main__":
    main()
