# ML Training and Lifecycle Platform

[![CI](https://github.com/pinnamanenisahithchowdary-sketch/ml-training-lifecycle-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/pinnamanenisahithchowdary-sketch/ml-training-lifecycle-platform/actions/workflows/ci.yml)

**Product problem:** Model work is hard to trust when teams cannot reproduce
which data, code, parameters, and evaluation results produced a model version.
That makes validation, release decisions, and rollback harder than they
should be.

**What I built:** A from-scratch portfolio implementation by
**Sahith Chowdary Pinnamaneni** (AI Software Engineer at Plaid; previously
Software Development Engineer at Goldman Sachs) of an ML training and
lifecycle platform covering dataset preparation, validation, training,
experiment tracking, model versioning, evaluation, deployment, and monitoring.

**Impact in this implementation:** Every run records a dataset fingerprint,
seeded data splits, metrics, and model metadata, so a version can be traced
back to its inputs and promoted through stages with evidence. Technologies
come last: Python, PyTorch, Spark, Airflow, MLflow, DVC, and AWS.

## Honest scope

- This is a **portfolio implementation written from scratch** to demonstrate
  the lifecycle end to end: it is not production infrastructure and makes
  no claim about scale, throughput, or any employer's systems.
- The **core runs on the Python standard library alone** (Python ≥ 3.10):
  dataset validation, seeded splits, a genuinely trainable pure-Python
  logistic-regression model, metrics, experiment tracking, a versioned
  model registry, drift checks, and prediction logging.
- **PyTorch / Spark / Airflow / MLflow / DVC / AWS are adapter interfaces
  and examples with local fallbacks**, import-guarded so nothing heavy is
  required to run the demo or tests. Where an integration is only an
  interface or example, this README says so.
- The demo data is **synthetic**, generated in code from a known linear
  rule and labeled as such everywhere it appears.

## Why this was published on GitHub later

This project was already part of my resume and portfolio work, but it was not
previously published in a public GitHub repository. I am adding it now to
consolidate my projects in one place for recruiters and hiring managers to
review. This repository is a clean, from-scratch portfolio implementation of
the project described on my resume, using only sample or synthetic data and
no employer code or data.

## Features

- **Reproducible dataset preparation**: CSV loading, synthetic generator,
  stratified train/val/test split with a fixed seed, and a SHA-256 dataset
  fingerprint recorded with every run and model version.
- **Validation**: schema/width checks, null/NaN/inf detection, per-feature
  range checks, label checks, class-balance warnings.
- **Training support**: full-batch gradient-descent logistic regression
  with feature standardisation and L2; the same fit/predict/serialise
  contract a PyTorch trainer would implement behind an adapter.
- **Experiment tracking**: tracker interface with a local JSON tracker by
  default and an optional MLflow adapter (`MLflowTracker`).
- **Model versioning**: local directory registry with immutable versions,
  metadata (metrics, params, dataset fingerprint, run id), and stage
  promotion across `dev` → `staging` → `production`.
- **Evaluation**: accuracy, precision, recall, F1, confusion matrix on
  validation and test splits.
- **Deployment & monitoring helpers**: stage-based model loading,
  append-only JSONL prediction logging, and a feature-drift check
  (mean shift in reference-standard-deviation units).
- **Scalable backend execution (interfaces/examples)**: pipeline logic is
  a plain callable (`run_training`) an Airflow task or job worker can run;
  example Airflow DAG, Spark data-prep stage, DVC pipeline, and an S3
  storage adapter with a local-filesystem fallback are included.

## Architecture

```mermaid
flowchart LR
    A[Data source<br/>CSV / synthetic] --> B[Validate<br/>schema, ranges, labels]
    B --> C[Fingerprint +<br/>seeded split]
    C --> D[Train<br/>logistic regression core<br/>PyTorch adapter contract]
    D --> E[Evaluate<br/>accuracy / P / R / F1]
    E --> F[Track run<br/>local JSON or MLflow]
    E --> G[Register version<br/>local registry or S3]
    G --> H[Promote<br/>dev → staging → production]
    H --> I[Serve / predict<br/>prediction log]
    I --> J[Monitor<br/>drift check]
    J -. retrain .-> B
    K[Airflow DAG / backend worker] -. orchestrates .-> B
    L[Spark data prep] -. prepares .-> A
    M[DVC] -. versions data + params .-> A
```

## Tech stack

| Layer | Core (runs today) | Optional integration |
|---|---|---|
| Language | Python 3.10+ stdlib | - |
| Training | Pure-Python logistic regression | PyTorch (same contract, adapter) |
| Data prep | CSV + validation + fingerprint | Spark example (`examples/`) |
| Orchestration | CLI / plain callables | Airflow DAG example (`dags/`) |
| Tracking | Local JSON tracker | MLflow adapter + compose profile |
| Registry/storage | Local directory registry | AWS S3 adapter (boto3) |
| Data versioning | Dataset fingerprint | DVC pipeline example (`dvc.yaml`) |
| Packaging | `pyproject.toml`, Dockerfile | docker-compose (optional MLflow) |

## Project structure

```
ml-training-lifecycle-platform/
├── README.md
├── pyproject.toml · requirements.txt · requirements-optional.txt
├── Dockerfile · docker-compose.yml · dvc.yaml · .gitignore
├── ml_lifecycle/
│   ├── config.py       # dataclass config + env overrides
│   ├── data.py         # synthetic gen, CSV, validation, split, fingerprint
│   ├── model.py        # logistic regression + metrics
│   ├── tracking.py     # tracker interface, local JSON, MLflow adapter
│   ├── registry.py     # versioned registry, stages, local/S3 storage
│   ├── monitoring.py   # drift check, prediction logger
│   ├── cli.py          # run_training pipeline + CLI commands
│   ├── __init__.py · __main__.py
├── dags/ml_training_dag.py        # Airflow example (import-guarded)
├── examples/spark_data_prep.py    # Spark example (import-guarded)
└── tests/test_ml_lifecycle.py     # stdlib unittest suite
```

## Quickstart

No installs needed for the core:

```bash
python3 -m ml_lifecycle demo     # end-to-end demo on synthetic data
python3 -m unittest discover -s tests -v
```

The demo validates, splits, trains, evaluates, tracks, registers v1,
promotes it to `staging`, logs sample predictions, and runs a drift check
against a deliberately shifted synthetic batch: printing a JSON summary.
Artifacts land under `.ml_lifecycle/` (registry, tracking, prediction log).

Optional integrations:

```bash
pip install -r requirements-optional.txt   # MLflow, PySpark, boto3, DVC, ...
docker compose up app                      # demo in a container
docker compose --profile mlflow up         # + local MLflow tracking server
```

## CLI usage

```bash
python3 -m ml_lifecycle demo
python3 -m ml_lifecycle train --data data/train.csv --epochs 300
python3 -m ml_lifecycle train                       # synthetic data
python3 -m ml_lifecycle evaluate --stage staging
python3 -m ml_lifecycle evaluate --version 2 --data data/test.csv
python3 -m ml_lifecycle register --model-file model.json
python3 -m ml_lifecycle promote --version 2 --stage production
```

CSV input needs a header with `feature_a,feature_b,feature_c,label`.
Common flags: `--name`, `--seed`, `--registry-dir`; `train`/`demo` also
accept `--tracker local|mlflow`. Configuration can also come from
`ML_LIFECYCLE_*` environment variables (see `ml_lifecycle/config.py`).

## Limitations

- The pure-Python model is for demonstrating the lifecycle; it is not a
  substitute for PyTorch/scikit-learn at real data scale, and there is no
  GPU, distributed training, or hyperparameter search.
- Drift detection is a simple mean-shift smoke alarm: no PSI/KS tests,
  label/concept drift, alerting, or dashboards.
- The local registry/tracker are single-machine JSON/filesystem stores:
  no locking, auth, or multi-user concurrency. MLflow/S3 adapters cover
  the path to shared infrastructure but are not exercised by the tests.
- Airflow, Spark, and DVC pieces are examples showing the integration
  points, not a deployed cluster/pipeline.
- No serving layer (HTTP API) is included; prediction logging and
  stage-based loading are the deployment-side helpers provided.
