"""Standalone inference: no MLflow connection or training required."""
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, StrictStr, StringConstraints

Message = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[Message] = Field(min_length=1, max_length=100)


@asynccontextmanager
async def lifespan(app):
    directory = Path(os.environ.get("MODEL_DIR", "models/v2"))
    app.state.metadata = json.loads((directory / "metadata.json").read_text())
    model_path = directory / "pipeline.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != app.state.metadata["sha256"]:
        raise RuntimeError("Model checksum mismatch")
    app.state.pipeline = joblib.load(model_path)
    yield


app = FastAPI(title="SMS filter, variant 2", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.metadata["version"], "image_tag": app.state.metadata["image_tag"]}


@app.post("/predict")
def predict(body: PredictRequest):
    pipeline = app.state.pipeline
    spam_column = list(pipeline.classes_).index("spam")
    return {"predictions": pipeline.predict(body.texts).tolist(),
            "spam_probability": pipeline.predict_proba(body.texts)[:, spam_column].tolist(),
            "model_version": app.state.metadata["version"]}
