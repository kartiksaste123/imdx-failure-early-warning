import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .config import BUNDLE_PATH, CATEGORY_COLS, MODEL_VERSION
from .predict import predict_frame

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
Decision = Literal["alert", "ok", "review"]
DECISIONS: dict[int, Decision] = {-1: "review", 0: "ok", 1: "alert"}
LANDING_HTML = Path(__file__).with_name("landing.html").read_text(encoding="utf-8")


class Job(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    job_id: NonEmpty | None = None
    tenant_id: NonEmpty
    file_type: NonEmpty
    size_mb: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    protocol: NonEmpty
    source: NonEmpty
    region: NonEmpty
    job_start_ts: datetime
    hour_of_day: Annotated[int, Field(ge=0, le=23)]
    day_of_week: Annotated[int, Field(ge=0, le=6)]
    concurrent_jobs: NonNegativeInt
    queue_depth: NonNegativeInt
    dest_latency_ms: NonNegativeInt
    chunk_size_mb: Annotated[int, Field(gt=0)]
    quota_warning: Annotated[int, Field(ge=0, le=1)]

    @field_validator("job_start_ts", mode="before")
    @classmethod
    def parse_timestamp(cls, value):
        if not isinstance(value, str) or len(value) <= 10 or value[10] not in "T ":
            raise ValueError("job_start_ts must be an ISO date and time")
        timestamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        return timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)


class JobBatch(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    jobs: list[Job]


class Reason(BaseModel):
    feature: str
    contribution: float
    direction: str


class Prediction(BaseModel):
    p_fail: float
    decision: Decision
    reasons: list[Reason]
    model_version: str


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_BUNDLE_PATH", BUNDLE_PATH))
    app.state.bundle = joblib.load(path)
    yield


app = FastAPI(title="IMDX Failure Early Warning", version=MODEL_VERSION, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def score_jobs(jobs: list[Job], bundle) -> list[Prediction]:
    if not jobs:
        return []
    records = [job.model_dump() for job in jobs]
    for index, record in enumerate(records):
        if record["job_id"] is None:
            record["job_id"] = f"request_{index}"
    try:
        scores = predict_frame(pd.DataFrame.from_records(records), bundle, include_reasons=True)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    predictions = []
    for score in scores.itertuples(index=False):
        triggers = [
            {
                "feature": feature,
                "contribution": 0.0,
                "direction": "ood_unseen_value" if feature in CATEGORY_COLS else "ood_above_training_limit",
            }
            for feature in score.ood_features
        ]
        predictions.append(Prediction(
            p_fail=score.p_fail,
            decision=DECISIONS[score.decision],
            reasons=[*score.reasons, *triggers],
            model_version=bundle["model_version"],
        ))
    return predictions


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def landing():
    return LANDING_HTML.replace("{{MODEL_VERSION}}", MODEL_VERSION)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=Prediction)
def predict(job: Job, request: Request):
    return score_jobs([job], request.app.state.bundle)[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: JobBatch, request: Request):
    bundle = request.app.state.bundle
    predictions = score_jobs(batch.jobs, bundle)
    return BatchPrediction(predictions=predictions, count=len(predictions), model_version=bundle["model_version"])
