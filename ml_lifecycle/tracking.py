"""Experiment tracking: local JSON tracker + optional MLflow adapter.

The interface is the contract; the local tracker is the default so the
project runs with stdlib only. ``MLflowTracker`` import-guards ``mlflow``
and fails with a clear message when it is not installed.
"""
from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path


class ExperimentTracker(ABC):
    @abstractmethod
    def start_run(self, run_name: str) -> str: ...
    @abstractmethod
    def log_params(self, params: dict) -> None: ...
    @abstractmethod
    def log_metrics(self, metrics: dict) -> None: ...
    @abstractmethod
    def end_run(self, status: str = "finished") -> None: ...


class LocalJSONTracker(ExperimentTracker):
    """Writes one ``<run_id>/run.json`` per run under ``base_dir``."""

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self._run: dict | None = None
        self._run_dir: Path | None = None

    def start_run(self, run_name: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        self._run_dir = self.base_dir / run_id
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._run = {
            "run_id": run_id,
            "run_name": run_name,
            "started_at_unix": time.time(),
            "params": {},
            "metrics": {},
            "status": "running",
        }
        self._flush()
        return run_id

    def _flush(self) -> None:
        if self._run is not None and self._run_dir is not None:
            (self._run_dir / "run.json").write_text(
                json.dumps(self._run, indent=2, default=str), encoding="utf-8"
            )

    def log_params(self, params: dict) -> None:
        self._require_run()["params"].update(params)
        self._flush()

    def log_metrics(self, metrics: dict) -> None:
        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        self._require_run()["metrics"].update(flat)
        self._flush()

    def end_run(self, status: str = "finished") -> None:
        run = self._require_run()
        run["status"] = status
        run["ended_at_unix"] = time.time()
        self._flush()

    def _require_run(self) -> dict:
        if self._run is None:
            raise RuntimeError("start_run must be called first")
        return self._run


class MLflowTracker(ExperimentTracker):
    """Optional adapter; requires ``pip install mlflow`` (see optional reqs)."""

    def __init__(self, experiment: str = "ml-lifecycle", tracking_uri: str | None = None):
        try:
            import mlflow  # noqa: F401  (import-guarded optional dependency)
        except ImportError as exc:
            raise RuntimeError(
                "MLflowTracker requires the optional 'mlflow' package; "
                "install requirements-optional.txt or use tracker='local'"
            ) from exc
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def start_run(self, run_name: str) -> str:
        run = self._mlflow.start_run(run_name=run_name)
        return run.info.run_id

    def log_params(self, params: dict) -> None:
        self._mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict) -> None:
        self._mlflow.log_metrics(
            {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        )

    def end_run(self, status: str = "finished") -> None:
        self._mlflow.end_run(status="FINISHED" if status == "finished" else "FAILED")


def get_tracker(kind: str, base_dir: str | Path) -> ExperimentTracker:
    if kind == "local":
        return LocalJSONTracker(base_dir)
    if kind == "mlflow":
        return MLflowTracker()
    raise ValueError(f"unknown tracker kind: {kind!r}")
