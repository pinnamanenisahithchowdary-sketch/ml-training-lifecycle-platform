"""Example Spark data-prep stage (import-guarded; PySpark is optional).

Shows where distributed preparation plugs into the same contracts the core
uses (schema columns + per-feature means for validation/drift). Without
PySpark it falls back to a pure-Python aggregation over synthetic data so
the example still runs; no Spark cluster is required or claimed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run-from-repo bootstrap

from ml_lifecycle.data import FEATURE_NAMES, feature_stats, generate_synthetic


def prepare_with_spark(csv_path: str) -> dict:
    """Aggregate feature means with Spark; raises if PySpark is absent."""
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise RuntimeError(
            "prepare_with_spark requires the optional 'pyspark' package"
        ) from exc
    spark = SparkSession.builder.appName("ml-lifecycle-data-prep").getOrCreate()
    try:
        df = spark.read.csv(csv_path, header=True, inferSchema=True)
        missing = [c for c in FEATURE_NAMES if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        row = df.select(*[F.mean(c).alias(c) for c in FEATURE_NAMES]).first()
        return {"rows": df.count(), "feature_means": row.asDict()}
    finally:
        spark.stop()


def prepare_local_fallback() -> dict:
    ds = generate_synthetic()
    means, _ = feature_stats(ds.X)
    return {
        "rows": len(ds),
        "feature_means": dict(zip(ds.feature_names, means)),
        "note": "synthetic data, pure-Python fallback (PySpark not used)",
    }


if __name__ == "__main__":
    print(prepare_local_fallback())
