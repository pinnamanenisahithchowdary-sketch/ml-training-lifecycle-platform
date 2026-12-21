"""Model registry/versioning + storage adapter (local default, S3 optional).

Local layout::

    <base>/<model_name>/v1/{model.json,metadata.json}
    <base>/<model_name>/stages/{dev,staging,production}.json  -> {"version": n}

Promotion moves a stage pointer; versions themselves are immutable.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .model import LogisticRegression

STAGES = ("dev", "staging", "production")


class StorageAdapter(ABC):
    """Minimal text-object storage contract (local FS now, S3 when configured)."""

    @abstractmethod
    def put_text(self, key: str, text: str) -> None: ...
    @abstractmethod
    def get_text(self, key: str) -> str: ...
    @abstractmethod
    def exists(self, key: str) -> bool: ...


class LocalStorage(StorageAdapter):
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)

    def _path(self, key: str) -> Path:
        return self.base_dir / key

    def put_text(self, key: str, text: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def get_text(self, key: str) -> str:
        return self._path(key).read_text(encoding="utf-8")

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class S3Storage(StorageAdapter):
    """Optional AWS adapter; requires boto3 and a bucket. Not used by tests."""

    def __init__(self, bucket: str, prefix: str = "ml-lifecycle/"):
        try:
            import boto3  # import-guarded optional dependency
        except ImportError as exc:
            raise RuntimeError(
                "S3Storage requires the optional 'boto3' package; "
                "install requirements-optional.txt or use LocalStorage"
            ) from exc
        if not bucket:
            raise ValueError("bucket is required for S3Storage")
        self.bucket = bucket
        self.prefix = prefix
        self._client = boto3.client("s3")

    def put_text(self, key: str, text: str) -> None:
        self._client.put_object(
            Bucket=self.bucket, Key=self.prefix + key, Body=text.encode("utf-8")
        )

    def get_text(self, key: str) -> str:
        obj = self._client.get_object(Bucket=self.bucket, Key=self.prefix + key)
        return obj["Body"].read().decode("utf-8")

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self.prefix + key)
            return True
        except Exception:
            return False


class ModelRegistry:
    def __init__(self, base_dir: str | Path, storage: StorageAdapter | None = None):
        self.base_dir = Path(base_dir)
        self.storage = storage or LocalStorage(self.base_dir)

    def _versions(self, name: str) -> list[int]:
        model_dir = self.base_dir / name
        if not model_dir.exists():
            return []
        versions = []
        for child in model_dir.iterdir():
            if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
                versions.append(int(child.name[1:]))
        return sorted(versions)

    def register(
        self,
        name: str,
        model: LogisticRegression,
        metrics: dict,
        params: dict | None = None,
        dataset_fingerprint: str | None = None,
        run_id: str | None = None,
    ) -> int:
        """Store a new immutable version; returns its version number."""
        version = (max(self._versions(name)) + 1) if self._versions(name) else 1
        metadata = {
            "name": name,
            "version": version,
            "stage": "dev",
            "created_at_unix": time.time(),
            "metrics": metrics,
            "params": params or {},
            "dataset_fingerprint": dataset_fingerprint,
            "run_id": run_id,
        }
        self.storage.put_text(
            f"{name}/v{version}/model.json", json.dumps(model.to_dict(), indent=2)
        )
        self.storage.put_text(
            f"{name}/v{version}/metadata.json", json.dumps(metadata, indent=2, default=str)
        )
        self._set_stage_pointer(name, "dev", version)
        return version

    def list_versions(self, name: str) -> list[int]:
        return self._versions(name)

    def get_metadata(self, name: str, version: int) -> dict:
        key = f"{name}/v{version}/metadata.json"
        if not self.storage.exists(key):
            raise KeyError(f"no such model version: {name} v{version}")
        return json.loads(self.storage.get_text(key))

    def _set_stage_pointer(self, name: str, stage: str, version: int) -> None:
        self.storage.put_text(
            f"{name}/stages/{stage}.json",
            json.dumps({"name": name, "stage": stage, "version": version}, indent=2),
        )

    def promote(self, name: str, version: int, stage: str) -> dict:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        metadata = self.get_metadata(name, version)  # raises if missing
        metadata["stage"] = stage
        metadata["promoted_at_unix"] = time.time()
        self.storage.put_text(
            f"{name}/v{version}/metadata.json", json.dumps(metadata, indent=2, default=str)
        )
        self._set_stage_pointer(name, stage, version)
        return metadata

    def stage_version(self, name: str, stage: str) -> int:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        key = f"{name}/stages/{stage}.json"
        if not self.storage.exists(key):
            raise KeyError(f"no version promoted to {stage!r} for {name!r}")
        return int(json.loads(self.storage.get_text(key))["version"])

    def load_model(
        self, name: str, version: int | None = None, stage: str | None = None
    ) -> LogisticRegression:
        if version is None:
            version = self.stage_version(name, stage or "production")
        key = f"{name}/v{version}/model.json"
        if not self.storage.exists(key):
            raise KeyError(f"no such model version: {name} v{version}")
        return LogisticRegression.from_dict(json.loads(self.storage.get_text(key)))
