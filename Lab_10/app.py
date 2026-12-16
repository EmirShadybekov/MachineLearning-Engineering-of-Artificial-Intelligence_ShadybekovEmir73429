"""
Lab 10: Task 2 - FastAPI Inference Service with Startup Model Loading, Validation & Request Logging
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import json
import time
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(LAB_DIR)
sys.path.insert(0, os.path.join(LAB_DIR, "src"))

from schemas import (
    FASHION_CLASSES,
    PredictRequest,
    PredictResponse,
    HealthResponse,
    validate_and_prepare_input,
    softmax_np,
)

DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "project", "models", "teacher_oversized.onnx")
LOG_PATH = os.path.join(LAB_DIR, "logs", "requests.jsonl")


class ModelState:
    session: ort.InferenceSession = None
    input_name: str = None
    model_path: str = DEFAULT_MODEL_PATH


state = ModelState()


def load_onnx_session():
    model_path = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.exists(model_path):
        fallback = os.path.join(REPO_ROOT, "Lab_08", "results", "teacher_oversized.onnx")
        if os.path.exists(fallback):
            model_path = fallback
    if os.path.exists(model_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        state.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        state.input_name = state.session.get_inputs()[0].name
        state.model_path = model_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_onnx_session()
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    yield


app = FastAPI(
    title="Fashion-MNIST Edge Inference Service",
    description="Lab 10 MLOps REST API - Student: Emir Shadybekov (73429)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return clear 400 Bad Request on malformed JSON / Pydantic schema violations."""
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request payload", "details": exc.errors()},
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    if state.session is None:
        load_onnx_session()
    return HealthResponse(
        status="ok" if state.session is not None else "degraded",
        model_loaded=state.session is not None,
        model_path=os.path.relpath(state.model_path, REPO_ROOT) if os.path.exists(state.model_path) else "missing",
        input_schema="28x28 grayscale float32 normalized [-5.0, 5.0]",
        output_schema="10 class probabilities",
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if state.session is None:
        load_onnx_session()
    if state.session is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    t_start = time.perf_counter()
    try:
        tensor, input_hash = validate_and_prepare_input(req.image)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))

    logits = state.session.run(None, {state.input_name: tensor})[0]
    probs = softmax_np(logits)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    latency_ms = (time.perf_counter() - t_start) * 1000.0

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "prediction": pred_idx,
        "predicted_label": FASHION_CLASSES[pred_idx],
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
        "input_mean": round(float(np.mean(tensor)), 5),
        "input_std": round(float(np.std(tensor)), 5),
    }
    log_file = os.environ.get("REQUEST_LOG_PATH", LOG_PATH)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return PredictResponse(
        prediction=pred_idx,
        predicted_label=FASHION_CLASSES[pred_idx],
        confidence=round(confidence, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=round(latency_ms, 4),
        input_hash=input_hash,
    )
