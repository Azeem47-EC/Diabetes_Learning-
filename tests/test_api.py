"""API integration tests for Clinical Diabetes GlassBox ML FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def test_health_and_diabetes_dataset() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    ds_res = client.get("/api/datasets")
    assert ds_res.status_code == 200
    datasets = ds_res.json()["datasets"]
    assert len(datasets) == 1
    assert datasets[0]["dataset_id"] == "diabetes"
    assert len(datasets[0]["raw_feature_specs"]) == 8
    assert len(datasets[0]["feature_specs"]) == 10


def test_train_inspect_threshold_and_counterfactual() -> None:
    for model_type in ("neural_net", "logistic_regression", "decision_tree"):
        train_res = client.post(
            "/api/train",
            json={"dataset_id": "diabetes", "model_type": model_type, "hyperparams": {}},
        )
        assert train_res.status_code == 200
        train_data = train_res.json()
        model_key = train_data["model_key"]
        assert train_data["evaluation"]["test_acc"] >= 0.70
        assert len(train_data["model_comparison"]) == 3

        inspect_res = client.post(
            "/api/inspect",
            json={
                "model_key": model_key,
                "sample": {
                    "Pregnancies": 6,
                    "Glucose": 168,
                    "BloodPressure": 78,
                    "SkinThickness": 35,
                    "Insulin": 190,
                    "BMI": 36.5,
                    "DiabetesPedigreeFunction": 0.72,
                    "Age": 49,
                },
                "feat_x": "Glucose",
                "feat_y": "BMI",
                "threshold": 0.35,
            },
        )
        assert inspect_res.status_code == 200
        body = inspect_res.json()
        assert body["prediction"]["threshold"] == 0.35
        assert len(body["preprocessing_trace"]) == 10
        assert len(body["shapley"]["contributions"]) == 10
        assert len(body["clinical_twins"]) == 3
        assert "changes" in body["counterfactual"]
        assert len(body["decision_surface"]["prob_grid"]) == 34
