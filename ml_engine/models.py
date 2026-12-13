"""Glass-box ML model wrappers: Neural Network, Logistic Regression, Decision Tree, and Clinical Evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier

from ml_engine.datasets import DatasetBundle
from ml_engine.neural_net import EpochSnapshot, GlassBoxMLP, _sigmoid


class GlassBoxLogistic:
    """Gradient-Descent Logistic Regression with epoch history and log-odds trace."""

    def __init__(self, learning_rate: float = 0.08, epochs: int = 120, l2_reg: float = 0.05) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.weights: np.ndarray = np.array([])
        self.bias: float = 0.0
        self.history: list[dict[str, float]] = []
        self.snapshots: list[EpochSnapshot] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> GlassBoxLogistic:
        n_samples, n_features = X_train.shape
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.history = []
        self.snapshots = []

        snap_epochs = set(np.unique(np.round(np.linspace(0, self.epochs, 14)).astype(int)).tolist())
        eps = 1e-9

        for epoch in range(0, self.epochs + 1):
            z_tr = X_train @ self.weights + self.bias
            p_tr = np.clip(_sigmoid(z_tr), eps, 1.0 - eps)
            tr_loss = float(
                -np.mean(y_train * np.log(p_tr) + (1.0 - y_train) * np.log(1.0 - p_tr))
                + 0.5 * (self.l2_reg / n_samples) * float(np.sum(self.weights ** 2))
            )
            tr_acc = float(np.mean((p_tr >= 0.5) == y_train))

            if X_test is not None and y_test is not None:
                z_te = X_test @ self.weights + self.bias
                p_te = np.clip(_sigmoid(z_te), eps, 1.0 - eps)
                te_loss = float(
                    -np.mean(y_test * np.log(p_te) + (1.0 - y_test) * np.log(1.0 - p_te))
                    + 0.5 * (self.l2_reg / n_samples) * float(np.sum(self.weights ** 2))
                )
                te_acc = float(np.mean((p_te >= 0.5) == y_test))
            else:
                te_loss, te_acc = tr_loss, tr_acc

            grad_norm = 0.0
            if epoch < self.epochs:
                err = p_tr - y_train
                dw = (X_train.T @ err) / n_samples + (self.l2_reg / n_samples) * self.weights
                db = float(np.mean(err))
                grad_norm = float(np.sqrt(np.sum(dw ** 2) + db ** 2))
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

            self.history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "test_loss": round(te_loss, 5),
                "train_acc": round(tr_acc, 4),
                "test_acc": round(te_acc, 4),
                "grad_norm": round(grad_norm, 5),
            })

            if epoch in snap_epochs:
                self.snapshots.append(
                    EpochSnapshot(
                        epoch=epoch,
                        train_loss=round(tr_loss, 5),
                        test_loss=round(te_loss, 5),
                        train_acc=round(tr_acc, 4),
                        test_acc=round(te_acc, 4),
                        weights=[self.weights.reshape(-1, 1).copy()],
                        biases=[np.array([[self.bias]])],
                    )
                )

        return self

    def predict_proba(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        X_2d = np.atleast_2d(X)
        if snapshot_idx is not None:
            snap = self.snapshots[snapshot_idx]
            w = snap.weights[0].ravel()
            b = float(snap.biases[0][0, 0])
        else:
            w = self.weights
            b = self.bias
        p1 = _sigmoid(X_2d @ w + b)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        return (self.predict_proba(X, snapshot_idx=snapshot_idx)[:, 1] >= 0.5).astype(int)

    def trace_sample(
        self,
        x_scaled: np.ndarray,
        dataset: DatasetBundle,
        snapshot_idx: int | None = None,
    ) -> dict[str, Any]:
        if snapshot_idx is not None:
            snap = self.snapshots[snapshot_idx]
            w = snap.weights[0].ravel()
            b = float(snap.biases[0][0, 0])
            epoch_num = snap.epoch
        else:
            w = self.weights
            b = self.bias
            epoch_num = self.epochs

        terms = []
        logit = b
        for idx, name in enumerate(dataset.model_feature_names):
            contrib = float(w[idx] * x_scaled[idx])
            logit += contrib
            terms.append({
                "feature": name,
                "label": dataset.feature_specs[idx].label,
                "weight": round(float(w[idx]), 4),
                "scaled_value": round(float(x_scaled[idx]), 4),
                "log_odds_contribution": round(contrib, 4),
            })

        prob = float(_sigmoid(np.array([logit]))[0])
        sigmoid_curve = [
            {"z": round(float(z), 2), "p": round(float(_sigmoid(np.array([z]))[0]), 4)}
            for z in np.linspace(-6.0, 6.0, 49)
        ]

        return {
            "epoch": epoch_num,
            "bias": round(b, 4),
            "logit": round(float(logit), 5),
            "probability": round(prob, 5),
            "terms": sorted(terms, key=lambda t: abs(t["log_odds_contribution"]), reverse=True),
            "sigmoid_curve": sigmoid_curve,
        }


class GlassBoxDecisionTree:
    """CART Decision Tree with full node tree export and active sample path trace."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 10, random_state: int = 42) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.history: list[dict[str, float]] = []
        self.snapshots: list[EpochSnapshot] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> GlassBoxDecisionTree:
        self.clf.fit(X_train, y_train)
        self.history = []
        for depth in range(1, max(self.max_depth + 3, 7)):
            probe = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
            ).fit(X_train, y_train)
            tr_acc = float(probe.score(X_train, y_train))
            te_acc = float(probe.score(X_test, y_test)) if X_test is not None and y_test is not None else tr_acc
            self.history.append({
                "epoch": depth,
                "train_loss": round(1.0 - tr_acc, 4),
                "test_loss": round(1.0 - te_acc, 4),
                "train_acc": round(tr_acc, 4),
                "test_acc": round(te_acc, 4),
                "grad_norm": float(probe.get_n_leaves()),
            })
        return self

    def predict_proba(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        return self.clf.predict_proba(np.atleast_2d(X))

    def predict(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        return self.clf.predict(np.atleast_2d(X))

    def export_tree_and_trace(self, x_scaled: np.ndarray, dataset: DatasetBundle) -> dict[str, Any]:
        tree = self.clf.tree_
        feature_names = dataset.model_feature_names
        labels = [s.label for s in dataset.feature_specs]

        x_2d = np.atleast_2d(x_scaled)
        node_indicator = self.clf.decision_path(x_2d)
        active_nodes = set(node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]].tolist())
        leaf_id = int(self.clf.apply(x_2d)[0])

        nodes: list[dict[str, Any]] = []
        active_rules: list[dict[str, Any]] = []

        for node_id in range(tree.node_count):
            left = int(tree.children_left[node_id])
            right = int(tree.children_right[node_id])
            is_leaf = left == right
            counts = tree.value[node_id][0].tolist()
            total = float(sum(counts))
            prob_pos = float(counts[1] / total) if total > 0 else 0.5
            is_active = node_id in active_nodes

            if is_leaf:
                nodes.append({
                    "id": node_id,
                    "is_leaf": True,
                    "is_active": is_active,
                    "is_final_leaf": node_id == leaf_id,
                    "gini": round(float(tree.impurity[node_id]), 4),
                    "samples": int(tree.n_node_samples[node_id]),
                    "counts": [int(round(c)) for c in counts],
                    "prob_positive": round(prob_pos, 4),
                    "predicted_class": 1 if prob_pos >= 0.5 else 0,
                    "left_child": None,
                    "right_child": None,
                })
            else:
                feat_idx = int(tree.feature[node_id])
                thresh_scaled = float(tree.threshold[node_id])
                thresh_raw = dataset.to_raw_units(feat_idx, thresh_scaled)
                sample_raw = dataset.to_raw_units(feat_idx, float(x_scaled[feat_idx]))
                spec = dataset.feature_specs[feat_idx]

                rule_text = f"{spec.label} <= {thresh_raw:.2f}"
                sample_display = f"{sample_raw:.2f}"
                went_left = bool(x_scaled[feat_idx] <= thresh_scaled)

                if is_active:
                    active_rules.append({
                        "node_id": node_id,
                        "feature": feature_names[feat_idx],
                        "label": labels[feat_idx],
                        "rule": rule_text,
                        "sample_value": sample_display,
                        "threshold_raw": round(thresh_raw, 3),
                        "threshold_scaled": round(thresh_scaled, 3),
                        "direction": "True (Left)" if went_left else "False (Right)",
                        "next_node": left if went_left else right,
                        "gini_before": round(float(tree.impurity[node_id]), 4),
                    })

                nodes.append({
                    "id": node_id,
                    "is_leaf": False,
                    "is_active": is_active,
                    "active_direction": ("left" if went_left else "right") if is_active else None,
                    "feature": feature_names[feat_idx],
                    "label": labels[feat_idx],
                    "rule": rule_text,
                    "threshold_scaled": round(thresh_scaled, 4),
                    "threshold_raw": round(thresh_raw, 3),
                    "gini": round(float(tree.impurity[node_id]), 4),
                    "samples": int(tree.n_node_samples[node_id]),
                    "counts": [int(round(c)) for c in counts],
                    "prob_positive": round(prob_pos, 4),
                    "left_child": left,
                    "right_child": right,
                })

        return {
            "max_depth": int(self.clf.get_depth()),
            "n_leaves": int(self.clf.get_n_leaves()),
            "leaf_id": leaf_id,
            "probability": round(float(self.predict_proba(x_2d)[0, 1]), 5),
            "active_path": sorted(active_nodes),
            "active_rules": active_rules,
            "nodes": nodes,
        }


@dataclass
class ModelEvaluation:
    threshold: float
    train_acc: float
    test_acc: float
    roc_auc: float
    precision: float
    recall: float
    specificity: float
    f1: float
    confusion_matrix: list[list[int]]
    roc_curve: list[dict[str, float]]


def evaluate_model(model: Any, dataset: DatasetBundle, threshold: float = 0.5) -> ModelEvaluation:
    y_tr_prob = model.predict_proba(dataset.X_train)[:, 1]
    y_te_prob = model.predict_proba(dataset.X_test)[:, 1]

    y_tr_pred = (y_tr_prob >= threshold).astype(int)
    y_te_pred = (y_te_prob >= threshold).astype(int)

    cm_arr = confusion_matrix(dataset.y_test, y_te_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm_arr[0, 0]), int(cm_arr[0, 1]), int(cm_arr[1, 0]), int(cm_arr[1, 1])
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    fpr, tpr, thresholds = roc_curve(dataset.y_test, y_te_prob)
    if len(fpr) > 40:
        idx = np.linspace(0, len(fpr) - 1, 40).astype(int)
        fpr, tpr, thresholds = fpr[idx], tpr[idx], thresholds[idx]

    roc_points = [
        {"fpr": round(float(f), 4), "tpr": round(float(t), 4), "threshold": round(float(min(th, 1.0)), 4)}
        for f, t, th in zip(fpr, tpr, thresholds)
    ]

    return ModelEvaluation(
        threshold=round(float(threshold), 3),
        train_acc=round(float(accuracy_score(dataset.y_train, y_tr_pred)), 4),
        test_acc=round(float(accuracy_score(dataset.y_test, y_te_pred)), 4),
        roc_auc=round(float(roc_auc_score(dataset.y_test, y_te_prob)), 4),
        precision=round(float(precision_score(dataset.y_test, y_te_pred, zero_division=0)), 4),
        recall=round(float(recall_score(dataset.y_test, y_te_pred, zero_division=0)), 4),
        specificity=round(specificity, 4),
        f1=round(float(f1_score(dataset.y_test, y_te_pred, zero_division=0)), 4),
        confusion_matrix=[[tn, fp], [fn, tp]],
        roc_curve=roc_points,
    )


def build_and_train_model(
    model_type: str,
    dataset: DatasetBundle,
    hyperparams: dict[str, Any] | None = None,
) -> Any:
    hp = hyperparams or {}
    if model_type == "neural_net":
        hidden = hp.get("hidden_layers", [6, 4])
        activation = hp.get("activation", "tanh")
        lr = float(hp.get("learning_rate", 0.02))
        epochs = int(hp.get("epochs", 110))
        l2_reg = float(hp.get("l2_reg", 0.45))
        model = GlassBoxMLP(
            hidden_layers=hidden,
            activation=activation,
            learning_rate=lr,
            epochs=epochs,
            l2_reg=l2_reg,
        )
        return model.fit(dataset.X_train, dataset.y_train, dataset.X_test, dataset.y_test)

    if model_type == "logistic_regression":
        lr = float(hp.get("learning_rate", 0.08))
        epochs = int(hp.get("epochs", 120))
        l2 = float(hp.get("l2_reg", 0.05))
        model = GlassBoxLogistic(learning_rate=lr, epochs=epochs, l2_reg=l2)
        return model.fit(dataset.X_train, dataset.y_train, dataset.X_test, dataset.y_test)

    if model_type == "decision_tree":
        max_depth = int(hp.get("max_depth", 4))
        min_samples_leaf = int(hp.get("min_samples_leaf", 10))
        model = GlassBoxDecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf)
        return model.fit(dataset.X_train, dataset.y_train, dataset.X_test, dataset.y_test)

    raise ValueError(f"Unsupported model_type: {model_type}")
