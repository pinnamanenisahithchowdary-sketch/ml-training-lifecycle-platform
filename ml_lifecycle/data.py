"""Dataset preparation, validation, splitting, and fingerprinting.

Pure stdlib. In a scaled deployment the same contracts (schema, ranges,
fingerprint, seeded split) are what a Spark/Airflow data-prep stage would
enforce before handing data to training; see ``examples/spark_data_prep.py``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

FEATURE_NAMES = ["feature_a", "feature_b", "feature_c"]


@dataclass
class Dataset:
    X: list[list[float]]
    y: list[int]
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    class_counts: dict[int, int] = field(default_factory=dict)


def generate_synthetic(n: int = 300, seed: int = 42, shift: float = 0.0) -> Dataset:
    """Clearly-labeled SYNTHETIC sample data for demo/tests only.

    Labels come from a known linear rule plus noise, so a logistic model
    should beat chance. ``shift`` offsets feature_a (used to demo drift).
    This is not real-world data and supports no claim about any real system.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []
    for _ in range(n):
        a = rng.gauss(0.0, 1.0) + shift
        b = rng.gauss(0.0, 1.0)
        c = rng.gauss(0.0, 1.0)
        logit = 1.4 * a - 1.1 * b + 0.6 * c + rng.gauss(0.0, 0.7)
        X.append([a, b, c])
        y.append(1 if logit > 0 else 0)
    return Dataset(X=X, y=y)


def load_csv(path: str | Path, feature_names: list[str], label: str = "label") -> Dataset:
    """Load a CSV with a header row; raises ValueError on malformed cells."""
    X: list[list[float]] = []
    y: list[int] = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in [*feature_names, label] if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        for i, row in enumerate(reader, start=2):
            try:
                X.append([float(row[name]) for name in feature_names])
                y.append(int(float(row[label])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"bad value on CSV line {i}: {row!r}") from exc
    return Dataset(X=X, y=y, feature_names=list(feature_names))


def validate_dataset(
    ds: Dataset,
    ranges: dict[str, tuple[float, float]] | None = None,
    min_rows: int = 10,
) -> ValidationReport:
    """Schema, null/NaN, range, and label checks. Never mutates the data."""
    errors: list[str] = []
    warnings: list[str] = []
    if len(ds.X) != len(ds.y):
        errors.append(f"X/y length mismatch: {len(ds.X)} vs {len(ds.y)}")
    if len(ds.y) < min_rows:
        errors.append(f"too few rows: {len(ds.y)} < {min_rows}")
    width = len(ds.feature_names)
    if width == 0:
        errors.append("no features declared")
    for i, row in enumerate(ds.X):
        if len(row) != width:
            errors.append(f"row {i}: expected {width} features, got {len(row)}")
            break
        for j, value in enumerate(row):
            name = ds.feature_names[j]
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                errors.append(f"row {i}: {name} is null/NaN/inf")
            elif ranges and name in ranges:
                lo, hi = ranges[name]
                if not lo <= value <= hi:
                    errors.append(f"row {i}: {name}={value} outside [{lo}, {hi}]")
        if len(errors) > 20:  # keep reports readable
            errors.append("... further errors truncated")
            break
    counts: dict[int, int] = {}
    for label in ds.y:
        if label not in (0, 1):
            errors.append(f"label must be 0/1, got {label}")
            break
        counts[label] = counts.get(label, 0) + 1
    if len(counts) == 1 and ds.y:
        warnings.append("only one class present; model cannot learn a boundary")
    if counts and min(counts.values()) / max(1, len(ds.y)) < 0.05:
        warnings.append("minority class under 5% of rows; metrics may mislead")
    return ValidationReport(
        ok=not errors, errors=errors, warnings=warnings,
        n_rows=len(ds.y), class_counts=counts,
    )


def fingerprint(ds: Dataset) -> str:
    """Stable SHA-256 over feature names + rounded values (reproducibility)."""
    canonical = json.dumps(
        {
            "features": ds.feature_names,
            "X": [[round(v, 8) for v in row] for row in ds.X],
            "y": ds.y,
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_dataset(
    ds: Dataset, seed: int = 42, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> tuple[Dataset, Dataset, Dataset]:
    """Stratified, seed-reproducible train/val/test split."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("invalid split fractions")
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(ds.y):
        by_class.setdefault(label, []).append(idx)
    parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for indices in by_class.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = int(round(n * test_fraction))
        n_val = int(round(n * val_fraction))
        parts["test"].extend(shuffled[:n_test])
        parts["val"].extend(shuffled[n_test : n_test + n_val])
        parts["train"].extend(shuffled[n_test + n_val :])

    def take(idxs: list[int]) -> Dataset:
        idxs = sorted(idxs)
        return Dataset(
            X=[ds.X[i] for i in idxs],
            y=[ds.y[i] for i in idxs],
            feature_names=list(ds.feature_names),
        )

    return take(parts["train"]), take(parts["val"]), take(parts["test"])


def feature_stats(X: list[list[float]]) -> tuple[list[float], list[float]]:
    """Per-feature (means, population stds); std floored to avoid div-by-zero."""
    if not X:
        return [], []
    width = len(X[0])
    means = [sum(row[j] for row in X) / len(X) for j in range(width)]
    stds = []
    for j in range(width):
        var = sum((row[j] - means[j]) ** 2 for row in X) / len(X)
        stds.append(max(math.sqrt(var), 1e-9))
    return means, stds
