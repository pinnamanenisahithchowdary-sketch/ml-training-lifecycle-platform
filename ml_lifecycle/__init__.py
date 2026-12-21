"""ML Training and Lifecycle Platform (from-scratch portfolio implementation).

Stdlib-only core: dataset validation, seeded splits, a trainable pure-Python
logistic regression, metrics, local experiment tracking, a versioned model
registry with stage promotion, drift checks, and prediction logging.
PyTorch / Spark / Airflow / MLflow / DVC / AWS appear as optional,
import-guarded adapters and examples — never as hard dependencies.
"""
from .config import Config
from .data import Dataset, fingerprint, generate_synthetic, split_dataset, validate_dataset
from .model import LogisticRegression, evaluate
from .monitoring import PredictionLogger, drift_check
from .registry import ModelRegistry
from .tracking import LocalJSONTracker

__version__ = "0.1.0"
__all__ = [
    "Config", "Dataset", "LogisticRegression", "ModelRegistry",
    "LocalJSONTracker", "PredictionLogger", "drift_check", "evaluate",
    "fingerprint", "generate_synthetic", "split_dataset", "validate_dataset",
]
