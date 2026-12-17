.PHONY: run predict drift serve test

run:
	python -m src.imdx.train

predict:
	python -m src.imdx.predict --input "$(INPUT)" --output "$(OUTPUT)"

drift:
	python drift_report.py --reference artifacts/model_bundle.joblib --batch data/train.csv --month 2026-06 --output artifacts/drift_report.json --by-week

serve:
	uvicorn src.imdx.api:app --host 0.0.0.0 --port "$${PORT:-8000}" --log-level "$$(printf '%s' "$${LOG_LEVEL:-INFO}" | tr '[:upper:]' '[:lower:]')"

test:
	PYTHONPATH=. pytest -q
