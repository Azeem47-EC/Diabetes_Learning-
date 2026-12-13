"""Glass-box clinical explainability: Exact Shapley, 2D boundaries, counterfactual recourse, and clinical twins."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score

from ml_engine.datasets import DatasetBundle


def compute_exact_shapley(
    model: Any,
    x_scaled: np.ndarray,
    dataset: DatasetBundle,
    snapshot_idx: int | None = None,
    bg_size: int = 36,
) -> dict[str, Any]:
    """Compute exact game-theoretic Shapley values over all 2^d feature coalitions."""
    n_features = len(dataset.model_feature_names)
    rng = np.random.default_rng(123)
    n_train = dataset.X_train.shape[0]
    bg_idx = rng.choice(n_train, size=min(bg_size, n_train), replace=False)
    bg = dataset.X_train[bg_idx]
    B = bg.shape[0]

    n_masks = 1 << n_features
    masks = ((np.arange(n_masks)[:, None] & (1 << np.arange(n_features))) > 0)

    x_tile = np.broadcast_to(x_scaled[None, None, :], (n_masks, B, n_features))
    bg_tile = np.broadcast_to(bg[None, :, :], (n_masks, B, n_features))
    coalitions = np.where(masks[:, None, :], x_tile, bg_tile).reshape(n_masks * B, n_features)

    if snapshot_idx is not None and hasattr(model, "snapshots") and model.snapshots:
        probs = model.predict_proba(coalitions, snapshot_idx=snapshot_idx)[:, 1]
    else:
        probs = model.predict_proba(coalitions)[:, 1]

    v = probs.reshape(n_masks, B).mean(axis=1)
    base_value = float(v[0])
    predicted_value = float(v[-1])

    fact = [math.factorial(k) for k in range(n_features + 1)]
    denom = float(fact[n_features])

    shap_values: list[dict[str, Any]] = []
    for i in range(n_features):
        bit = 1 << i
        phi = 0.0
        for mask in range(n_masks):
            if mask & bit:
                continue
            s_size = mask.bit_count()
            weight = (fact[s_size] * fact[n_features - s_size - 1]) / denom
            phi += weight * float(v[mask | bit] - v[mask])

        spec = dataset.feature_specs[i]
        shap_values.append({
            "feature": spec.name,
            "label": spec.label,
            "shap_value": round(phi, 5),
            "abs_shap": round(abs(phi), 5),
            "direction": "positive" if phi >= 0 else "negative",
            "scaled_value": round(float(x_scaled[i]), 4),
        })

    shap_sorted = sorted(shap_values, key=lambda item: item["abs_shap"], reverse=True)
    return {
        "base_value": round(base_value, 5),
        "predicted_value": round(predicted_value, 5),
        "sum_check": round(base_value + sum(item["shap_value"] for item in shap_values), 5),
        "contributions": shap_sorted,
    }


def compute_permutation_importance(
    model: Any,
    dataset: DatasetBundle,
    n_repeats: int = 10,
) -> list[dict[str, Any]]:
    """Measure global feature importance via test-set accuracy drop under permutation."""
    rng = np.random.default_rng(7)
    base_acc = float(accuracy_score(dataset.y_test, model.predict(dataset.X_test)))
    importances: list[dict[str, Any]] = []

    for i, spec in enumerate(dataset.feature_specs):
        drops: list[float] = []
        X_perm = dataset.X_test.copy()
        orig_col = dataset.X_test[:, i].copy()
        for _ in range(n_repeats):
            X_perm[:, i] = rng.permutation(orig_col)
            perm_acc = float(accuracy_score(dataset.y_test, model.predict(X_perm)))
            drops.append(base_acc - perm_acc)
        mean_drop = float(np.mean(drops))
        std_drop = float(np.std(drops))
        importances.append({
            "feature": spec.name,
            "label": spec.label,
            "importance": round(max(mean_drop, 0.0), 5),
            "raw_drop": round(mean_drop, 5),
            "std": round(std_drop, 5),
        })

    return sorted(importances, key=lambda item: item["importance"], reverse=True)


def compute_decision_surface(
    model: Any,
    dataset: DatasetBundle,
    x_scaled: np.ndarray,
    feat_x: str,
    feat_y: str,
    grid_size: int = 34,
    snapshot_idx: int | None = None,
) -> dict[str, Any]:
    """Compute 2D conditional probability surface while keeping derived clinical biomarkers consistent."""
    names = dataset.model_feature_names
    ix = names.index(feat_x)
    iy = names.index(feat_y)
    spec_x = dataset.feature_specs[ix]
    spec_y = dataset.feature_specs[iy]

    raw_x_all = np.concatenate([dataset.X_train_raw[feat_x].to_numpy(), dataset.X_test_raw[feat_x].to_numpy()])
    raw_y_all = np.concatenate([dataset.X_train_raw[feat_y].to_numpy(), dataset.X_test_raw[feat_y].to_numpy()])

    x_min, x_max = float(np.min(raw_x_all)), float(np.max(raw_x_all))
    y_min, y_max = float(np.min(raw_y_all)), float(np.max(raw_y_all))

    x_pad = max((x_max - x_min) * 0.05, 0.25)
    y_pad = max((y_max - y_min) * 0.05, 0.25)
    gx_raw = np.linspace(x_min - x_pad, x_max + x_pad, grid_size)
    gy_raw = np.linspace(y_min - y_pad, y_max + y_pad, grid_size)

    XX_raw, YY_raw = np.meshgrid(gx_raw, gy_raw)
    base_raw = np.array([dataset.to_raw_units(k, float(x_scaled[k])) for k in range(len(names))])
    grid_raw = np.tile(base_raw, (grid_size * grid_size, 1))
    grid_raw[:, ix] = XX_raw.ravel()
    grid_raw[:, iy] = YY_raw.ravel()

    # Keep engineered biomarkers physically consistent whenever Glucose/Insulin/BMI vary
    if {"Glucose", "Insulin", "BMI", "HOMA_IR_Proxy", "Metabolic_Load"}.issubset(names):
        ig = names.index("Glucose")
        ii = names.index("Insulin")
        ib = names.index("BMI")
        ih = names.index("HOMA_IR_Proxy")
        im = names.index("Metabolic_Load")
        if feat_x in ("Glucose", "Insulin", "BMI") or feat_y in ("Glucose", "Insulin", "BMI"):
            grid_raw[:, ih] = (grid_raw[:, ig] * grid_raw[:, ii]) / 405.0
            grid_raw[:, im] = (grid_raw[:, ig] * grid_raw[:, ib]) / 1000.0

    grid_scaled = (grid_raw - dataset.scaler_means) / dataset.scaler_stds

    if snapshot_idx is not None and hasattr(model, "snapshots") and model.snapshots:
        probs = model.predict_proba(grid_scaled, snapshot_idx=snapshot_idx)[:, 1]
        test_preds = model.predict(dataset.X_test, snapshot_idx=snapshot_idx)
    else:
        probs = model.predict_proba(grid_scaled)[:, 1]
        test_preds = model.predict(dataset.X_test)

    prob_grid = np.round(probs.reshape(grid_size, grid_size), 4).tolist()

    test_points = []
    for row_idx in range(len(dataset.y_test)):
        test_points.append({
            "x": round(float(dataset.X_test_raw.iloc[row_idx][feat_x]), 3),
            "y": round(float(dataset.X_test_raw.iloc[row_idx][feat_y]), 3),
            "y_true": int(dataset.y_test[row_idx]),
            "y_pred": int(test_preds[row_idx]),
            "correct": bool(int(dataset.y_test[row_idx]) == int(test_preds[row_idx])),
            "split": "test",
        })

    probe_x = round(dataset.to_raw_units(ix, float(x_scaled[ix])), 3)
    probe_y = round(dataset.to_raw_units(iy, float(x_scaled[iy])), 3)

    return {
        "feat_x": feat_x,
        "feat_y": feat_y,
        "label_x": spec_x.label,
        "label_y": spec_y.label,
        "x_range": [round(float(gx_raw[0]), 3), round(float(gx_raw[-1]), 3)],
        "y_range": [round(float(gy_raw[0]), 3), round(float(gy_raw[-1]), 3)],
        "prob_grid": prob_grid,
        "probe": {"x": probe_x, "y": probe_y},
        "points": test_points,
    }


def compute_counterfactual_recourse(
    model: Any,
    raw_sample: dict[str, Any],
    dataset: DatasetBundle,
    threshold: float = 0.5,
    snapshot_idx: int | None = None,
) -> dict[str, Any]:
    """Find minimal realistic changes to modifiable biomarkers (Glucose, BMI, BP, Insulin) that flip the prediction."""
    imputed_raw, _ = dataset.impute_raw_dict(raw_sample)
    x_orig_scaled, _ = dataset.transform_sample_with_trace(imputed_raw)
    if snapshot_idx is not None and hasattr(model, "snapshots") and model.snapshots:
        orig_prob = float(model.predict_proba(x_orig_scaled.reshape(1, -1), snapshot_idx=snapshot_idx)[0, 1])
    else:
        orig_prob = float(model.predict_proba(x_orig_scaled.reshape(1, -1))[0, 1])

    is_positive = orig_prob >= threshold
    target_direction = "reduce_risk" if is_positive else "tipping_point"

    # Only clinically modifiable biomarkers can change (Age, Pregnancies, Pedigree stay fixed)
    modifiable_specs = [s for s in dataset.raw_feature_specs if s.modifiable]
    modifiable_names = [s.name for s in modifiable_specs]

    # Build a focused candidate grid over modifiable features (1D + 2D pairs on top clinical levers)
    candidates: list[dict[str, float]] = []
    for spec in modifiable_specs:
        cur = imputed_raw[spec.name]
        if is_positive:
            # Clinical improvement direction: lower Glucose, BMI, BP, Insulin toward healthy range
            vals = np.linspace(spec.min_val, cur, 18)
        else:
            # Tipping point warning: how much elevation flips risk >= threshold
            vals = np.linspace(cur, spec.max_val, 18)
        for v in vals:
            cand = dict(imputed_raw)
            cand[spec.name] = float(round(v / spec.step) * spec.step)
            candidates.append(cand)

    # Joint 2D search over Glucose + BMI (primary clinical intervention pair)
    g_spec = next(s for s in modifiable_specs if s.name == "Glucose")
    b_spec = next(s for s in modifiable_specs if s.name == "BMI")
    g_cur, b_cur = imputed_raw["Glucose"], imputed_raw["BMI"]
    g_grid = np.linspace(g_spec.min_val, g_cur, 12) if is_positive else np.linspace(g_cur, g_spec.max_val, 12)
    b_grid = np.linspace(b_spec.min_val, b_cur, 10) if is_positive else np.linspace(b_cur, b_spec.max_val, 10)
    for gv in g_grid:
        for bv in b_grid:
            cand = dict(imputed_raw)
            cand["Glucose"] = float(round(gv))
            cand["BMI"] = float(round(bv * 2) / 2)
            candidates.append(cand)

    # Vectorize evaluation of all candidates
    names = dataset.model_feature_names
    cand_matrix = np.zeros((len(candidates), len(names)), dtype=np.float64)
    for row_i, cand in enumerate(candidates):
        derived = dataset.compute_derived_values(cand)
        merged = {**cand, **derived}
        for col_j, fname in enumerate(names):
            cand_matrix[row_i, col_j] = (merged[fname] - dataset.scaler_means[col_j]) / dataset.scaler_stds[col_j]

    if snapshot_idx is not None and hasattr(model, "snapshots") and model.snapshots:
        cand_probs = model.predict_proba(cand_matrix, snapshot_idx=snapshot_idx)[:, 1]
    else:
        cand_probs = model.predict_proba(cand_matrix)[:, 1]

    # Normalized L1 distance over modifiable features only
    mod_indices = [names.index(n) for n in modifiable_names]
    dists = np.sum(np.abs(cand_matrix[:, mod_indices] - x_orig_scaled[mod_indices]), axis=1)

    if is_positive:
        goal_prob = max(threshold - 0.05, 0.15)
        valid_idx = np.where((cand_probs < goal_prob) & (dists > 1e-4))[0]
        if len(valid_idx) == 0:
            valid_idx = np.where((cand_probs < threshold) & (dists > 1e-4))[0]
    else:
        goal_prob = min(threshold + 0.05, 0.85)
        valid_idx = np.where((cand_probs >= goal_prob) & (dists > 1e-4))[0]
        if len(valid_idx) == 0:
            valid_idx = np.where((cand_probs >= threshold) & (dists > 1e-4))[0]

    if len(valid_idx) > 0:
        best_i = int(valid_idx[np.argmin(dists[valid_idx])])
        found = True
    else:
        # Fallback: pick candidate achieving maximum desirable probability shift
        best_i = int(np.argmin(cand_probs) if is_positive else np.argmax(cand_probs))
        found = False

    best_cand = candidates[best_i]
    best_prob = float(cand_probs[best_i])

    changes = []
    for spec in modifiable_specs:
        old_v = float(imputed_raw[spec.name])
        new_v = float(best_cand[spec.name])
        if abs(new_v - old_v) >= spec.step * 0.5:
            changes.append({
                "feature": spec.name,
                "label": spec.label,
                "unit": spec.unit,
                "from_val": round(old_v, 2),
                "to_val": round(new_v, 2),
                "delta": round(new_v - old_v, 2),
            })

    return {
        "mode": target_direction,
        "found_flip": found,
        "original_prob": round(orig_prob, 4),
        "target_prob": round(best_prob, 4),
        "threshold": round(threshold, 3),
        "changes": changes,
        "target_sample": {k: round(float(v), 2) for k, v in best_cand.items()},
    }


def find_nearest_clinical_twins(
    x_scaled: np.ndarray,
    dataset: DatasetBundle,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Find the k most clinically similar historical Kaggle patients in standardized feature space."""
    diffs = dataset.X_train - x_scaled[None, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=1))
    top_idx = np.argsort(dists)[:k]

    twins = []
    for rank, idx in enumerate(top_idx, start=1):
        row = dataset.X_train_raw.iloc[int(idx)]
        outcome = int(dataset.y_train[int(idx)])
        dist = float(dists[int(idx)])
        similarity = float(100.0 * np.exp(-0.25 * dist))
        twins.append({
            "rank": rank,
            "train_index": int(idx),
            "distance": round(dist, 3),
            "similarity_pct": round(similarity, 1),
            "actual_outcome": outcome,
            "outcome_label": dataset.positive_label if outcome == 1 else dataset.negative_label,
            "vitals": {
                "Glucose": round(float(row["Glucose"]), 1),
                "BMI": round(float(row["BMI"]), 1),
                "Insulin": round(float(row["Insulin"]), 1),
                "Age": int(round(float(row["Age"]))),
                "HOMA_IR_Proxy": round(float(row["HOMA_IR_Proxy"]), 2),
            },
        })
    return twins
