"""Example Airflow DAG (import-guarded; Airflow is an optional dependency).

Without Airflow installed this module still imports and exposes the plain
task callables, so the pipeline logic can be unit-tested / run by any
backend worker. With Airflow, it defines a daily DAG:
validate -> train/register -> drift check. Scheduling, retries, and
alerting would be configured per-environment in a real deployment.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run-from-repo bootstrap

from ml_lifecycle.cli import run_training
from ml_lifecycle.config import Config
from ml_lifecycle.data import generate_synthetic, validate_dataset
from ml_lifecycle.monitoring import drift_check


def task_validate() -> dict:
    ds = generate_synthetic()  # swap for a real data source in production
    report = validate_dataset(ds)
    if not report.ok:
        raise ValueError(report.errors)
    return {"n_rows": report.n_rows, "class_counts": report.class_counts}


def task_train() -> dict:
    return run_training(Config.from_env(), generate_synthetic())


def task_drift() -> dict:
    ref = generate_synthetic(seed=42)
    current = generate_synthetic(seed=43)
    return drift_check(ref.X, current.X, ref.feature_names).to_dict()


try:  # Optional dependency: only build the DAG when Airflow is present.
    from datetime import datetime, timedelta

    from airflow import DAG
    from airflow.operators.python import PythonOperator

    with DAG(
        dag_id="ml_training_lifecycle",
        schedule="@daily",
        start_date=datetime(2024, 1, 1),
        catchup=False,
        default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    ) as dag:
        validate = PythonOperator(task_id="validate", python_callable=task_validate)
        train = PythonOperator(task_id="train", python_callable=task_train)
        drift = PythonOperator(task_id="drift_check", python_callable=task_drift)
        validate >> train >> drift
except ImportError:  # pragma: no cover - exercised only without Airflow
    dag = None
