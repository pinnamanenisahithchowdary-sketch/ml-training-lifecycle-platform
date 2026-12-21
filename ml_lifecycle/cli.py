"""Pipeline orchestration + CLI: ``python -m ml_lifecycle <command>``.

Commands: demo | train | evaluate | register | promote.
The same ``run_training`` function is what an Airflow task or a backend
worker would call (see ``dags/ml_training_dag.py``); orchestration is kept
separate from the training logic so it can run locally, in a DAG, or in a
job queue without code changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .data import (
    FEATURE_NAMES,
    Dataset,
    fingerprint,
    generate_synthetic,
    load_csv,
    split_dataset,
    validate_dataset,
)
from .model import LogisticRegression, evaluate
from .monitoring import PredictionLogger, drift_check
from .registry import STAGES, ModelRegistry
from .tracking import get_tracker


def run_training(config: Config, dataset: Dataset) -> dict:
    """Validate -> split -> train -> evaluate -> track -> register."""
    config.validate()
    report = validate_dataset(dataset)
    if not report.ok:
        raise ValueError(f"dataset validation failed: {report.errors}")
    ds_fingerprint = fingerprint(dataset)
    train, val, test = split_dataset(
        dataset, seed=config.seed,
        val_fraction=config.val_fraction, test_fraction=config.test_fraction,
    )
    tracker = get_tracker(config.tracker, config.tracking_dir)
    run_id = tracker.start_run(run_name=f"train-{config.model_name}")
    try:
        params = {
            "seed": config.seed, "epochs": config.epochs,
            "learning_rate": config.learning_rate, "l2": config.l2,
            "n_rows": len(dataset), "dataset_fingerprint": ds_fingerprint,
        }
        tracker.log_params(params)
        model = LogisticRegression(
            learning_rate=config.learning_rate, epochs=config.epochs, l2=config.l2
        ).fit(train.X, train.y)
        val_metrics = evaluate(val.y, model.predict(val.X)) if val.y else {}
        test_metrics = evaluate(test.y, model.predict(test.X)) if test.y else {}
        tracker.log_metrics(
            {f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, float)}
            | {f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)}
        )
        registry = ModelRegistry(config.registry_dir)
        version = registry.register(
            config.model_name, model, metrics=test_metrics, params=params,
            dataset_fingerprint=ds_fingerprint, run_id=run_id,
        )
        tracker.end_run("finished")
    except Exception:
        tracker.end_run("failed")
        raise
    return {
        "run_id": run_id,
        "model_name": config.model_name,
        "model_version": version,
        "dataset_fingerprint": ds_fingerprint,
        "validation_warnings": report.warnings,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def run_demo(config: Config) -> dict:
    """End-to-end demo on clearly-labeled SYNTHETIC data.

    Trains, registers, promotes to staging, logs sample predictions, and
    runs a drift check against a deliberately shifted synthetic batch.
    """
    dataset = generate_synthetic(n=300, seed=config.seed)
    result = run_training(config, dataset)
    registry = ModelRegistry(config.registry_dir)
    registry.promote(config.model_name, result["model_version"], "staging")
    model = registry.load_model(config.model_name, stage="staging")
    logger = PredictionLogger(config.prediction_log)
    for row in dataset.X[:5]:
        prob = model.predict_proba([row])[0]
        logger.log(row, 1 if prob >= 0.5 else 0, prob,
                   config.model_name, result["model_version"])
    shifted = generate_synthetic(n=300, seed=config.seed + 1, shift=1.5)
    drift = drift_check(dataset.X, shifted.X, dataset.feature_names,
                        threshold=config.drift_threshold)
    result.update(
        {
            "data": "synthetic (generated in-code; not real-world data)",
            "promoted_to": "staging",
            "predictions_logged": 5,
            "prediction_log": str(config.prediction_log),
            "drift_check_vs_shifted_synthetic": drift.to_dict(),
        }
    )
    return result


def _load_dataset(args: argparse.Namespace) -> Dataset:
    if getattr(args, "data", None):
        return load_csv(args.data, FEATURE_NAMES)
    return generate_synthetic(n=300, seed=args.seed)


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config.from_env()
    cfg.seed = args.seed
    cfg.model_name = args.name
    if getattr(args, "registry_dir", None):
        cfg.registry_dir = Path(args.registry_dir)
        cfg.tracking_dir = Path(args.registry_dir).parent / "tracking"
        cfg.prediction_log = Path(args.registry_dir).parent / "predictions.jsonl"
    if getattr(args, "epochs", None):
        cfg.epochs = args.epochs
    if getattr(args, "tracker", None):
        cfg.tracker = args.tracker
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml_lifecycle", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--name", default="logistic-regression")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--registry-dir", default=None,
                       help="default: .ml_lifecycle/registry")

    p_demo = sub.add_parser("demo", help="end-to-end demo on synthetic data")
    common(p_demo)
    p_demo.add_argument("--epochs", type=int, default=300)
    p_demo.add_argument("--tracker", choices=["local", "mlflow"], default="local")

    p_train = sub.add_parser("train", help="train + register (CSV or synthetic)")
    common(p_train)
    p_train.add_argument("--data", default=None,
                         help="CSV with feature_a,feature_b,feature_c,label")
    p_train.add_argument("--epochs", type=int, default=300)
    p_train.add_argument("--tracker", choices=["local", "mlflow"], default="local")

    p_eval = sub.add_parser("evaluate", help="evaluate a registered version/stage")
    common(p_eval)
    p_eval.add_argument("--data", default=None)
    p_eval.add_argument("--version", type=int, default=None)
    p_eval.add_argument("--stage", choices=list(STAGES), default="staging")

    p_reg = sub.add_parser("register", help="register a saved model JSON file")
    common(p_reg)
    p_reg.add_argument("--model-file", required=True)

    p_promote = sub.add_parser("promote", help="promote a version to a stage")
    common(p_promote)
    p_promote.add_argument("--version", type=int, required=True)
    p_promote.add_argument("--stage", choices=list(STAGES), required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _config_from_args(args)
    try:
        if args.command == "demo":
            out = run_demo(cfg)
        elif args.command == "train":
            out = run_training(cfg, _load_dataset(args))
        elif args.command == "evaluate":
            registry = ModelRegistry(cfg.registry_dir)
            model = registry.load_model(cfg.model_name, version=args.version,
                                        stage=args.stage)
            ds = _load_dataset(args)
            out = {"model_name": cfg.model_name, "version": args.version,
                   "stage": args.stage, "metrics": evaluate(ds.y, model.predict(ds.X))}
        elif args.command == "register":
            model = LogisticRegression.load(args.model_file)
            version = ModelRegistry(cfg.registry_dir).register(
                cfg.model_name, model, metrics={}, params={"source": args.model_file}
            )
            out = {"model_name": cfg.model_name, "model_version": version}
        elif args.command == "promote":
            out = ModelRegistry(cfg.registry_dir).promote(
                cfg.model_name, args.version, args.stage
            )
        else:  # pragma: no cover - argparse enforces the choices
            raise ValueError(args.command)
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
