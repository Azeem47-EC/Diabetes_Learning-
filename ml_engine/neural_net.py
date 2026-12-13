"""Custom NumPy Multi-Layer Perceptron with full forward/backward trace and epoch snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _activate(z: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return np.maximum(0.0, z)
    if kind == "tanh":
        return np.tanh(z)
    if kind == "sigmoid":
        return _sigmoid(z)
    raise ValueError(f"Unsupported activation: {kind}")


def _activate_grad(z: np.ndarray, a: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return (z > 0.0).astype(np.float64)
    if kind == "tanh":
        return 1.0 - a ** 2
    if kind == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Unsupported activation: {kind}")


@dataclass
class EpochSnapshot:
    epoch: int
    train_loss: float
    test_loss: float
    train_acc: float
    test_acc: float
    weights: list[np.ndarray]
    biases: list[np.ndarray]


class GlassBoxMLP:
    """Multi-Layer Perceptron implemented in pure NumPy for complete mathematical transparency."""

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        activation: str = "tanh",
        learning_rate: float = 0.02,
        epochs: int = 110,
        l2_reg: float = 0.45,
        random_state: int = 42,
    ) -> None:
        self.hidden_layers = hidden_layers if hidden_layers is not None else [6, 4]
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.random_state = random_state

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.history: list[dict[str, float]] = []
        self.snapshots: list[EpochSnapshot] = []
        self.layer_sizes: list[int] = []

    def _init_params(self, input_dim: int) -> None:
        rng = np.random.default_rng(self.random_state)
        self.layer_sizes = [input_dim, *self.hidden_layers, 1]
        self.weights = []
        self.biases = []
        for idx in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[idx]
            fan_out = self.layer_sizes[idx + 1]
            if self.activation == "relu" and idx < len(self.layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

    def _forward(
        self,
        X: np.ndarray,
        weights: list[np.ndarray] | None = None,
        biases: list[np.ndarray] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        W_list = weights if weights is not None else self.weights
        b_list = biases if biases is not None else self.biases
        zs: list[np.ndarray] = []
        activations: list[np.ndarray] = [X]

        a = X
        n_layers = len(W_list)
        for idx in range(n_layers):
            z = a @ W_list[idx] + b_list[idx]
            zs.append(z)
            if idx == n_layers - 1:
                a = _sigmoid(z)
            else:
                a = _activate(z, self.activation)
            activations.append(a)
        return zs, activations

    def _bce_loss(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        weights: list[np.ndarray] | None = None,
    ) -> float:
        eps = 1e-9
        p = np.clip(y_prob.ravel(), eps, 1.0 - eps)
        y = y_true.ravel()
        bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        W_list = weights if weights is not None else self.weights
        l2 = 0.5 * self.l2_reg * sum(float(np.sum(w ** 2)) for w in W_list) / len(y)
        return float(bce + l2)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> GlassBoxMLP:
        self._init_params(X_train.shape[1])
        self.history = []
        self.snapshots = []

        y_tr = y_train.reshape(-1, 1).astype(np.float64)
        m = X_train.shape[0]

        # Adam state
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        snapshot_epochs = self._pick_snapshot_epochs(self.epochs)

        for epoch in range(0, self.epochs + 1):
            zs, acts = self._forward(X_train)
            tr_loss = self._bce_loss(y_train, acts[-1])
            tr_acc = float(np.mean((acts[-1].ravel() >= 0.5) == y_train))

            if X_test is not None and y_test is not None:
                _, te_acts = self._forward(X_test)
                te_loss = self._bce_loss(y_test, te_acts[-1])
                te_acc = float(np.mean((te_acts[-1].ravel() >= 0.5) == y_test))
            else:
                te_loss, te_acc = tr_loss, tr_acc

            grad_norm = 0.0
            if epoch < self.epochs:
                # Backward pass
                n_layers = len(self.weights)
                dW_list = [np.zeros_like(w) for w in self.weights]
                db_list = [np.zeros_like(b) for b in self.biases]

                dz = (acts[-1] - y_tr) / m
                for idx in reversed(range(n_layers)):
                    dW = acts[idx].T @ dz + (self.l2_reg / m) * self.weights[idx]
                    db = np.sum(dz, axis=0, keepdims=True)
                    dW_list[idx] = dW
                    db_list[idx] = db
                    if idx > 0:
                        da = dz @ self.weights[idx].T
                        dz = da * _activate_grad(zs[idx - 1], acts[idx], self.activation)

                grad_norm = float(np.sqrt(sum(float(np.sum(dw ** 2)) for dw in dW_list)))

                # Adam step
                t = epoch + 1
                for idx in range(n_layers):
                    m_w[idx] = beta1 * m_w[idx] + (1.0 - beta1) * dW_list[idx]
                    v_w[idx] = beta2 * v_w[idx] + (1.0 - beta2) * (dW_list[idx] ** 2)
                    m_b[idx] = beta1 * m_b[idx] + (1.0 - beta1) * db_list[idx]
                    v_b[idx] = beta2 * v_b[idx] + (1.0 - beta2) * (db_list[idx] ** 2)

                    mw_hat = m_w[idx] / (1.0 - beta1 ** t)
                    vw_hat = v_w[idx] / (1.0 - beta2 ** t)
                    mb_hat = m_b[idx] / (1.0 - beta1 ** t)
                    vb_hat = v_b[idx] / (1.0 - beta2 ** t)

                    self.weights[idx] -= self.learning_rate * mw_hat / (np.sqrt(vw_hat) + eps)
                    self.biases[idx] -= self.learning_rate * mb_hat / (np.sqrt(vb_hat) + eps)

            self.history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "test_loss": round(te_loss, 5),
                "train_acc": round(tr_acc, 4),
                "test_acc": round(te_acc, 4),
                "grad_norm": round(grad_norm, 5),
            })

            if epoch in snapshot_epochs:
                self.snapshots.append(
                    EpochSnapshot(
                        epoch=epoch,
                        train_loss=round(tr_loss, 5),
                        test_loss=round(te_loss, 5),
                        train_acc=round(tr_acc, 4),
                        test_acc=round(te_acc, 4),
                        weights=[w.copy() for w in self.weights],
                        biases=[b.copy() for b in self.biases],
                    )
                )

        return self

    @staticmethod
    def _pick_snapshot_epochs(epochs: int) -> set[int]:
        if epochs <= 15:
            return set(range(epochs + 1))
        pts = np.unique(np.round(np.geomspace(1, epochs, num=15)).astype(int))
        selected = {0, epochs, *pts.tolist()}
        return selected

    def predict_proba(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        X_2d = np.atleast_2d(X)
        if snapshot_idx is not None:
            snap = self.snapshots[snapshot_idx]
            _, acts = self._forward(X_2d, snap.weights, snap.biases)
        else:
            _, acts = self._forward(X_2d)
        p1 = acts[-1].ravel()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, snapshot_idx: int | None = None) -> np.ndarray:
        probs = self.predict_proba(X, snapshot_idx=snapshot_idx)[:, 1]
        return (probs >= 0.5).astype(int)

    def trace_sample(
        self,
        x_scaled: np.ndarray,
        feature_names: list[str],
        snapshot_idx: int | None = None,
    ) -> dict[str, Any]:
        """Return full neuron-by-neuron forward trace and backprop input saliency."""
        if snapshot_idx is not None:
            snap = self.snapshots[snapshot_idx]
            W_list, b_list = snap.weights, snap.biases
            epoch_num = snap.epoch
        else:
            W_list, b_list = self.weights, self.biases
            epoch_num = self.epochs

        x_2d = np.atleast_2d(x_scaled)
        zs, acts = self._forward(x_2d, W_list, b_list)

        # Input saliency: d(prob)/d(x_k) via chain rule
        n_layers = len(W_list)
        p_out = float(acts[-1][0, 0])
        dz = np.array([[p_out * (1.0 - p_out)]], dtype=np.float64)
        for idx in reversed(range(n_layers)):
            da = dz @ W_list[idx].T
            if idx > 0:
                dz = da * _activate_grad(zs[idx - 1], acts[idx], self.activation)
            else:
                input_saliency = da.ravel()

        layers_payload: list[dict[str, Any]] = []
        # Input layer
        layers_payload.append({
            "layer_index": 0,
            "name": "Input Layer",
            "activation": "identity",
            "neurons": [
                {
                    "index": j,
                    "label": feature_names[j],
                    "z": round(float(acts[0][0, j]), 4),
                    "a": round(float(acts[0][0, j]), 4),
                    "bias": 0.0,
                    "saliency": round(float(input_saliency[j]), 4),
                    "incoming": [],
                }
                for j in range(len(feature_names))
            ],
        })

        # Hidden + Output layers
        for l_idx in range(n_layers):
            W = W_list[l_idx]
            b = b_list[l_idx]
            prev_a = acts[l_idx][0]
            curr_z = zs[l_idx][0]
            curr_a = acts[l_idx + 1][0]
            is_output = l_idx == n_layers - 1
            act_name = "sigmoid" if is_output else self.activation
            layer_name = "Output Layer" if is_output else f"Hidden Layer {l_idx + 1}"

            neurons = []
            for j in range(W.shape[1]):
                incoming = [
                    {
                        "from_neuron": i,
                        "weight": round(float(W[i, j]), 4),
                        "prev_activation": round(float(prev_a[i]), 4),
                        "contribution": round(float(W[i, j] * prev_a[i]), 4),
                    }
                    for i in range(W.shape[0])
                ]
                neurons.append({
                    "index": j,
                    "label": "P(Positive)" if is_output else f"H{l_idx + 1}.{j + 1}",
                    "z": round(float(curr_z[j]), 4),
                    "a": round(float(curr_a[j]), 4),
                    "bias": round(float(b[0, j]), 4),
                    "incoming": incoming,
                })

            layers_payload.append({
                "layer_index": l_idx + 1,
                "name": layer_name,
                "activation": act_name,
                "neurons": neurons,
            })

        return {
            "epoch": epoch_num,
            "activation": self.activation,
            "layer_sizes": self.layer_sizes,
            "probability": round(p_out, 5),
            "logit": round(float(zs[-1][0, 0]), 5),
            "input_saliency": {
                feature_names[k]: round(float(input_saliency[k]), 4)
                for k in range(len(feature_names))
            },
            "layers": layers_payload,
        }
