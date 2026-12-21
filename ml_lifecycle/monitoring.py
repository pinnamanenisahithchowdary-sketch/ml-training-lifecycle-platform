"""Deployment/monitoring helpers: feature drift check + prediction logging.

Drift here is a deliberately simple, explainable check — per-feature mean
shift in reference-standard-deviation units — suitable as a smoke alarm,
not a substitute for a full drift suite (PSI/KS, label drift, alerting).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .data import feature_stats


@dataclass
class FeatureDrift:
    feature: str
    reference_mean: float
    current_mean: float
    shift_in_std: float
    drifted: bool


@dataclass
class DriftReport:
    drifted: bool
    threshold: float
    features: list[FeatureDrift] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "drifted": self.drifted,
            "threshold_std": self.threshold,
            "features": [vars(f) for f in self.features],
        }


def drift_check(
    reference_X: list[list[float]],
    current_X: list[list[float]],
    feature_names: list[str],
    threshold: float = 0.5,
) -> DriftReport:
    if not reference_X or not current_X:
        raise ValueError("reference and current data must be non-empty")
    ref_means, ref_stds = feature_stats(reference_X)
    cur_means, _ = feature_stats(current_X)
    if len(ref_means) != len(feature_names) or len(cur_means) != len(feature_names):
        raise ValueError("feature width does not match feature_names")
    features = []
    for j, name in enumerate(feature_names):
        shift = abs(cur_means[j] - ref_means[j]) / ref_stds[j]
        features.append(
            FeatureDrift(
                feature=name,
                reference_mean=ref_means[j],
                current_mean=cur_means[j],
                shift_in_std=shift,
                drifted=shift > threshold,
            )
        )
    return DriftReport(
        drifted=any(f.drifted for f in features), threshold=threshold, features=features
    )


class PredictionLogger:
    """Append-only JSONL prediction log (features, score, model version)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def log(
        self,
        features: list[float],
        prediction: int,
        probability: float,
        model_name: str,
        model_version: int | str,
    ) -> dict:
        record = {
            "ts_unix": time.time(),
            "features": features,
            "prediction": prediction,
            "probability": probability,
            "model_name": model_name,
            "model_version": model_version,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
