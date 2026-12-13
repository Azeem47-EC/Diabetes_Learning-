"""Unit tests for Clinical Diabetes GlassBox ML Engine."""

from __future__ import annotations

import numpy as np
import pytest

from ml_engine.datasets import load_dataset
from ml_engine.explainer import (
    compute_counterfactual_recourse,
    compute_decision_surface,
    compute_exact_shapley,
    find_nearest_clinical_twins,
)
from ml_engine.models import build_and_train_model, evaluate_model


def test_diabetes_loading_derived_features_and_zero_imputation() -> None:
    ds = load_dataset("diabetes")
    assert ds.X_train.shape[0] > 500
    assert ds.X_test.shape[0] > 100
    assert len(ds.raw_feature_specs) == 8
    assert len(ds.feature_specs) == 10  # 8 clinical + HOMA_IR_Proxy + Metabolic_Load
    assert not np.isnan(ds.X_train).any()
    assert not np.isnan(ds.X_test).any()

    # Verify zero-imputation and derived HOMA-IR math
    sample = dict(ds.presets[0]["values"])
    sample["Glucose"] = 0
    x_scaled, trace = ds.transform_sample_with_trace(sample)
    assert len(trace) == 10
    gluc = next(t for t in trace if t["feature"] == "Glucose")
    homa = next(t for t in trace if t["feature"] == "HOMA_IR_Proxy")
    ins = next(t for t in trace if t["feature"] == "Insulin")
    assert gluc["was_imputed"] is True
    assert gluc["imputed_value"] > 80
    expected_homa = (gluc["imputed_value"] * ins["imputed_value"]) / 405.0
    assert abs(homa["encoded_value"] - expected_homa) < 1e-2

    for step in trace:
        expected_z = (step["encoded_value"] - step["mean"]) / step["std"]
        assert abs(step["scaled_value"] - expected_z) < 1e-2


@pytest.mark.parametrize("model_type", ["neural_net", "logistic_regression", "decision_tree"])
def test_models_train_evaluate_and_exact_shapley_efficiency(model_type: str) -> None:
    ds = load_dataset("diabetes")
    model = build_and_train_model(model_type, ds)
    metrics = evaluate_model(model, ds, threshold=0.5)
    assert metrics.test_acc >= 0.70
    assert metrics.roc_auc >= 0.75
    assert 0.0 <= metrics.specificity <= 1.0

    x_scaled, _ = ds.transform_sample_with_trace(ds.presets[0]["values"])
    pred_prob = float(model.predict_proba(x_scaled.reshape(1, -1))[0, 1])

    shap = compute_exact_shapley(model, x_scaled, ds)
    assert len(shap["contributions"]) == 10
    assert abs(shap["predicted_value"] - pred_prob) < 1e-3
    assert abs(shap["sum_check"] - shap["predicted_value"]) < 1e-3


def test_counterfactual_recourse_and_clinical_twins() -> None:
    ds = load_dataset("diabetes")
    model = build_and_train_model("logistic_regression", ds)

    high_risk = ds.presets[0]["values"]
    cf = compute_counterfactual_recourse(model, high_risk, ds, threshold=0.5)
    assert cf["mode"] == "reduce_risk"
    assert cf["original_prob"] >= 0.5
    assert cf["target_prob"] < cf["original_prob"]
    assert cf["found_flip"] is True
    assert len(cf["changes"]) >= 1
    # Ensure non-modifiable features (Age, Pregnancies) never changed
    changed_names = {c["feature"] for c in cf["changes"]}
    assert "Age" not in changed_names
    assert "Pregnancies" not in changed_names

    x_scaled, _ = ds.transform_sample_with_trace(high_risk)
    twins = find_nearest_clinical_twins(x_scaled, ds, k=3)
    assert len(twins) == 3
    assert twins[0]["similarity_pct"] >= twins[1]["similarity_pct"] >= twins[2]["similarity_pct"]


def test_neural_net_trace_and_decision_tree_leaf() -> None:
    ds = load_dataset("diabetes")
    nn = build_and_train_model("neural_net", ds, {"epochs": 80, "hidden_layers": [5, 3]})
    assert nn.history[-1]["train_loss"] < nn.history[0]["train_loss"]
    x_scaled, _ = ds.transform_sample_with_trace(ds.presets[0]["values"])
    trace = nn.trace_sample(x_scaled, ds.model_feature_names)
    assert len(trace["layers"]) == 4

    tree = build_and_train_model("decision_tree", ds, {"max_depth": 4})
    exported = tree.export_tree_and_trace(x_scaled, ds)
    assert exported["active_rules"][-1]["next_node"] == exported["leaf_id"]

    surf = compute_decision_surface(nn, ds, x_scaled, feat_x="Glucose", feat_y="BMI", grid_size=20)
    assert len(surf["prob_grid"]) == 20
    assert len(surf["points"]) == len(ds.y_test)
