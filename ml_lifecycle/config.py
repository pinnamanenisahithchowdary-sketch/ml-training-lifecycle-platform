"""Configuration for the ML lifecycle platform (stdlib only)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Runtime configuration; every field can be overridden via environment.

    Environment variables are prefixed with ``ML_LIFECYCLE_`` (e.g.
    ``ML_LIFECYCLE_SEED=7``). No secrets are read here; cloud credentials, if
    an optional adapter needs them, belong to that adapter's own SDK chain.
    """

    model_name: str = "logistic-regression"
    registry_dir: Path = field(default_factory=lambda: Path(".ml_lifecycle/registry"))
    tracking_dir: Path = field(default_factory=lambda: Path(".ml_lifecycle/tracking"))
    prediction_log: Path = field(
        default_factory=lambda: Path(".ml_lifecycle/predictions.jsonl")
    )
    seed: int = 42
    epochs: int = 300
    learning_rate: float = 0.1
    l2: float = 0.001
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    drift_threshold: float = 0.5  # in reference-standard-deviation units
    tracker: str = "local"  # "local" | "mlflow" (optional dependency)

    @classmethod
    def from_env(cls, prefix: str = "ML_LIFECYCLE_") -> "Config":
        cfg = cls()
        env = os.environ
        if f"{prefix}MODEL_NAME" in env:
            cfg.model_name = env[f"{prefix}MODEL_NAME"]
        if f"{prefix}REGISTRY_DIR" in env:
            cfg.registry_dir = Path(env[f"{prefix}REGISTRY_DIR"])
        if f"{prefix}TRACKING_DIR" in env:
            cfg.tracking_dir = Path(env[f"{prefix}TRACKING_DIR"])
        if f"{prefix}SEED" in env:
            cfg.seed = int(env[f"{prefix}SEED"])
        if f"{prefix}EPOCHS" in env:
            cfg.epochs = int(env[f"{prefix}EPOCHS"])
        if f"{prefix}LEARNING_RATE" in env:
            cfg.learning_rate = float(env[f"{prefix}LEARNING_RATE"])
        if f"{prefix}TRACKER" in env:
            cfg.tracker = env[f"{prefix}TRACKER"]
        return cfg

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not (0.0 <= self.val_fraction < 1.0 and 0.0 <= self.test_fraction < 1.0):
            raise ValueError("val/test fractions must be in [0, 1)")
        if self.val_fraction + self.test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction must be < 1")
        if self.tracker not in {"local", "mlflow"}:
            raise ValueError("tracker must be 'local' or 'mlflow'")
