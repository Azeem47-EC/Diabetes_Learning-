"""FastAPI application exposing Clinical Diabetes GlassBox ML training, threshold calibration, and introspection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_engine.datasets import DatasetBundle, load_dataset
from ml_engine.explainer import (
    compute_counterfactual_recourse,
    compute_decision_surface,
    compute_exact_shapley,
    compute_permutation_importance,
    find_nearest_clinical_twins,
)
from ml_engine.models import build_and_train_model, evaluate_model

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="GlassBox Clinical Diabetes ML", version="2.0.0")

_DATASET_CACHE: dict[str, DatasetBundle] = {}
_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_COMPARISON_CACHE: list[dict[str, Any]] | None = None


def _get_dataset() -> DatasetBundle:
    if "diabetes" not in _DATASET_CACHE:
        _DATASET_CACHE["diabetes"] = load_dataset("diabetes")
    return _DATASET_CACHE["diabetes"]


def _get_model_comparison(ds: DatasetBundle) -> list[dict[str, Any]]:
    global _COMPARISON_CACHE
    if _COMPARISON_CACHE is not None:
        return _COMPARISON_CACHE

    labels = {
        "neural_net": "Neural Network (MLP)",
        "decision_tree": "Decision Tree (CART)",
        "logistic_regression": "Logistic Regression",
    }
    rows = []
    for m_type, title in labels.items():
        m = build_and_train_model(m_type, ds, {})
        ev = evaluate_model(m, ds, threshold=0.5)
        rows.append({
            "model_type": m_type,
            "name": title,
            "test_acc": ev.test_acc,
            "roc_auc": ev.roc_auc,
            "sensitivity": ev.recall,
            "specificity": ev.specificity,
            "f1": ev.f1,
        })
    _COMPARISON_CACHE = rows
    return rows


def _make_model_key(model_type: str, hyperparams: dict[str, Any]) -> str:
    payload = json.dumps({"d": "diabetes", "m": model_type, "h": hyperparams}, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"diabetes:{model_type}:{digest}"


class TrainRequest(BaseModel):
    dataset_id: str = "diabetes"
    model_type: str = "neural_net"
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    threshold: float = 0.5


class InspectRequest(BaseModel):
    model_key: str
    sample: dict[str, Any]
    feat_x: str | None = None
    feat_y: str | None = None
    snapshot_idx: int | None = None
    threshold: float = 0.5
    include_shap: bool = True
    include_surface: bool = True


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    ds = _get_dataset()
    return {
        "datasets": [
            {
                "dataset_id": ds.dataset_id,
                "name": ds.name,
                "kaggle_ref": ds.kaggle_ref,
                "description": ds.description,
                "target_name": ds.target_name,
                "positive_label": ds.positive_label,
                "negative_label": ds.negative_label,
                "raw_feature_specs": [asdict(s) for s in ds.raw_feature_specs],
                "feature_specs": [asdict(s) for s in ds.feature_specs],
                "presets": ds.presets,
                "summary": ds.raw_df_summary,
            }
        ]
    }


@app.post("/api/train")
def train_model(req: TrainRequest) -> dict[str, Any]:
    if req.dataset_id != "diabetes":
        raise HTTPException(status_code=404, detail="Only 'diabetes' dataset is enabled in this clinical studio.")

    ds = _get_dataset()
    key = _make_model_key(req.model_type, req.hyperparams)
    if key not in _MODEL_CACHE:
        try:
            model = build_and_train_model(req.model_type, ds, req.hyperparams)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        importance = compute_permutation_importance(model, ds)
        snapshots_meta = [
            {
                "idx": idx,
                "epoch": snap.epoch,
                "train_loss": snap.train_loss,
                "test_loss": snap.test_loss,
                "train_acc": snap.train_acc,
                "test_acc": snap.test_acc,
            }
            for idx, snap in enumerate(getattr(model, "snapshots", []))
        ]
        _MODEL_CACHE[key] = {
            "dataset_id": "diabetes",
            "model_type": req.model_type,
            "hyperparams": req.hyperparams,
            "model": model,
            "history": getattr(model, "history", []),
            "snapshots": snapshots_meta,
            "global_importance": importance,
        }

    entry = _MODEL_CACHE[key]
    evaluation = evaluate_model(entry["model"], ds, threshold=req.threshold)
    return {
        "model_key": key,
        "dataset_id": entry["dataset_id"],
        "model_type": entry["model_type"],
        "hyperparams": entry["hyperparams"],
        "evaluation": asdict(evaluation),
        "history": entry["history"],
        "snapshots": entry["snapshots"],
        "global_importance": entry["global_importance"],
        "model_comparison": _get_model_comparison(ds),
    }


@app.post("/api/inspect")
def inspect_sample(req: InspectRequest) -> dict[str, Any]:
    if req.model_key not in _MODEL_CACHE:
        raise HTTPException(status_code=404, detail="Model not trained or expired; call /api/train first.")

    entry = _MODEL_CACHE[req.model_key]
    ds = _get_dataset()
    model = entry["model"]
    model_type = entry["model_type"]
    threshold = max(0.05, min(0.95, float(req.threshold)))

    x_scaled, preprocessing_trace = ds.transform_sample_with_trace(req.sample)

    snap_idx = req.snapshot_idx
    if snap_idx is not None:
        snaps = getattr(model, "snapshots", [])
        if not snaps or snap_idx < 0 or snap_idx >= len(snaps):
            snap_idx = None

    if snap_idx is not None:
        prob = float(model.predict_proba(x_scaled.reshape(1, -1), snapshot_idx=snap_idx)[0, 1])
    else:
        prob = float(model.predict_proba(x_scaled.reshape(1, -1))[0, 1])

    pred_class = 1 if prob >= threshold else 0
    margin = abs(prob - threshold)
    risk_band = (
        "High Risk" if prob >= max(threshold + 0.15, 0.70)
        else "Borderline / Uncertain" if margin < 0.12
        else "Low Risk"
    )
    prediction = {
        "probability": round(prob, 5),
        "predicted_class": pred_class,
        "threshold": round(threshold, 3),
        "label": ds.positive_label if pred_class == 1 else ds.negative_label,
        "risk_band": risk_band,
        "confidence": round(max(prob, 1.0 - prob), 5),
    }

    if model_type == "neural_net":
        internals = model.trace_sample(x_scaled, ds.model_feature_names, snapshot_idx=snap_idx)
    elif model_type == "logistic_regression":
        internals = model.trace_sample(x_scaled, ds, snapshot_idx=snap_idx)
    elif model_type == "decision_tree":
        internals = model.export_tree_and_trace(x_scaled, ds)
    else:
        internals = {}

    shapley = (
        compute_exact_shapley(model, x_scaled, ds, snapshot_idx=snap_idx)
        if req.include_shap
        else None
    )

    feat_x = req.feat_x if req.feat_x in ds.model_feature_names else "Glucose"
    feat_y = req.feat_y if req.feat_y in ds.model_feature_names else "BMI"

    surface = (
        compute_decision_surface(model, ds, x_scaled, feat_x=feat_x, feat_y=feat_y, snapshot_idx=snap_idx)
        if req.include_surface
        else None
    )

    counterfactual = compute_counterfactual_recourse(
        model, req.sample, ds, threshold=threshold, snapshot_idx=snap_idx
    )
    clinical_twins = find_nearest_clinical_twins(x_scaled, ds, k=3)
    threshold_eval = asdict(evaluate_model(model, ds, threshold=threshold))

    return {
        "model_key": req.model_key,
        "model_type": model_type,
        "prediction": prediction,
        "threshold_evaluation": threshold_eval,
        "preprocessing_trace": preprocessing_trace,
        "model_internals": internals,
        "shapley": shapley,
        "decision_surface": surface,
        "counterfactual": counterfactual,
        "clinical_twins": clinical_twins,
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
