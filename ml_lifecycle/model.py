"""A tiny pure-Python logistic regression + evaluation metrics.

This is the stdlib training core: genuinely trainable (full-batch gradient
descent with feature standardisation and L2), so the whole lifecycle runs
with zero installs. A PyTorch model would implement the same
fit/predict_proba/to_dict contract behind an optional adapter; it is not
required here and no GPU/scale claim is made for this implementation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .data import feature_stats


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 300, l2: float = 0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.means: list[float] = []
        self.stds: list[float] = []
        self.loss_history: list[float] = []

    def _standardise(self, row: list[float]) -> list[float]:
        return [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegression":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and aligned")
        width = len(X[0])
        self.means, self.stds = feature_stats(X)
        Xs = [self._standardise(row) for row in X]
        self.weights = [0.0] * width
        self.bias = 0.0
        self.loss_history = []
        n = len(Xs)
        for _ in range(self.epochs):
            grad_w = [0.0] * width
            grad_b = 0.0
            loss = 0.0
            for row, label in zip(Xs, y):
                p = _sigmoid(sum(w * v for w, v in zip(self.weights, row)) + self.bias)
                err = p - label
                for j in range(width):
                    grad_w[j] += err * row[j]
                grad_b += err
                loss += -(label * math.log(max(p, 1e-12))
                          + (1 - label) * math.log(max(1 - p, 1e-12)))
            for j in range(width):
                grad = grad_w[j] / n + self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * grad
            self.bias -= self.learning_rate * (grad_b / n)
            self.loss_history.append(loss / n)
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        if not self.weights:
            raise RuntimeError("model is not fitted")
        return [
            _sigmoid(
                sum(w * v for w, v in zip(self.weights, self._standardise(row)))
                + self.bias
            )
            for row in X
        ]

    def predict(self, X: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def to_dict(self) -> dict:
        return {
            "type": "logistic_regression",
            "weights": self.weights,
            "bias": self.bias,
            "means": self.means,
            "stds": self.stds,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "final_loss": self.loss_history[-1] if self.loss_history else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticRegression":
        model = cls(
            learning_rate=data.get("learning_rate", 0.1),
            epochs=data.get("epochs", 300),
            l2=data.get("l2", 0.001),
        )
        model.weights = [float(w) for w in data["weights"]]
        model.bias = float(data["bias"])
        model.means = [float(v) for v in data["means"]]
        model.stds = [float(v) for v in data["stds"]]
        return model

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRegression":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --- Evaluation metrics -------------------------------------------------

def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true/y_pred length mismatch")
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            cm["tp"] += 1
        elif t == 0 and p == 1:
            cm["fp"] += 1
        elif t == 0 and p == 0:
            cm["tn"] += 1
        elif t == 1 and p == 0:
            cm["fn"] += 1
        else:
            raise ValueError("labels must be 0/1")
    return cm


def evaluate(y_true: list[int], y_pred: list[int]) -> dict:
    """Accuracy, precision, recall, F1, and the confusion matrix."""
    if not y_true:
        raise ValueError("cannot evaluate an empty set")
    cm = confusion_matrix(y_true, y_pred)
    total = sum(cm.values())
    accuracy = (cm["tp"] + cm["tn"]) / total
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
    recall = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "n": total,
    }
