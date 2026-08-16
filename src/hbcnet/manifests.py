"""Immutable execution-tuple and artifact-manifest helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


class ManifestValidationError(ValueError):
    """Raised when an execution manifest is incomplete or inconsistent."""


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_source_identity(repository: str | Path) -> dict[str, Any]:
    root = Path(repository)

    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        status = run("status", "--porcelain")
        remote = run("config", "--get", "remote.origin.url")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {
            "commit": None,
            "clean_worktree": None,
            "remote": None,
        }
    return {
        "commit": commit,
        "clean_worktree": status == "",
        "remote": remote or None,
    }


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    role: str
    path: str
    sha256: str
    bytes: int

    @classmethod
    def from_path(
        cls,
        role: str,
        path: str | Path,
        *,
        relative_to: str | Path | None = None,
    ) -> "ArtifactRecord":
        artifact_path = Path(path).resolve()
        displayed = artifact_path
        if relative_to is not None:
            try:
                displayed = artifact_path.relative_to(Path(relative_to).resolve())
            except ValueError:
                displayed = artifact_path
        return cls(
            role=role,
            path=displayed.as_posix(),
            sha256=sha256_file(artifact_path),
            bytes=artifact_path.stat().st_size,
        )


@dataclass(slots=True)
class ExecutionManifest:
    """Machine-readable realization of the paper's execution tuple Ω."""

    schema_version: str
    experiment_id: str
    created_utc: str
    source: dict[str, Any]
    artifacts: list[ArtifactRecord]
    training_configuration: dict[str, Any]
    decoding_configuration: dict[str, Any]
    checkpoint: dict[str, Any]
    predictions: list[ArtifactRecord] = field(default_factory=list)
    evaluator: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        *,
        experiment_id: str,
        repository: str | Path,
        artifact_paths: Mapping[str, str | Path],
        training_configuration: Mapping[str, Any],
        decoding_configuration: Mapping[str, Any],
        checkpoint_path: str | Path,
        checkpoint_epoch: int,
        prediction_paths: Iterable[str | Path] = (),
        evaluator: Mapping[str, Any] | None = None,
        notes: Iterable[str] = (),
    ) -> "ExecutionManifest":
        root = Path(repository).resolve()
        artifacts = [
            ArtifactRecord.from_path(role, path, relative_to=root)
            for role, path in sorted(artifact_paths.items())
        ]
        checkpoint_record = ArtifactRecord.from_path(
            "checkpoint",
            checkpoint_path,
            relative_to=root,
        )
        predictions = [
            ArtifactRecord.from_path(
                "semantic_prediction",
                path,
                relative_to=root,
            )
            for path in sorted(map(Path, prediction_paths))
        ]
        return cls(
            schema_version="1.0",
            experiment_id=experiment_id,
            created_utc=datetime.now(timezone.utc).isoformat(),
            source=git_source_identity(root),
            artifacts=artifacts,
            training_configuration=dict(training_configuration),
            decoding_configuration=dict(decoding_configuration),
            checkpoint={
                **asdict(checkpoint_record),
                "epoch": int(checkpoint_epoch),
            },
            predictions=predictions,
            evaluator=dict(evaluator or {}),
            notes=list(notes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "created_utc": self.created_utc,
            "source": self.source,
            "artifacts": [asdict(item) for item in self.artifacts],
            "training_configuration": self.training_configuration,
            "decoding_configuration": self.decoding_configuration,
            "checkpoint": self.checkpoint,
            "predictions": [asdict(item) for item in self.predictions],
            "evaluator": self.evaluator,
            "notes": self.notes,
        }

    def write(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def load_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ManifestValidationError("Manifest root must be an object")
    return payload


def validate_manifest(
    payload: Mapping[str, Any],
    *,
    require_clean_source: bool = True,
    verify_existing_paths_under: str | Path | None = None,
) -> list[str]:
    """Validate identity fields and optionally re-hash available local files."""

    errors: list[str] = []
    for key in (
        "schema_version",
        "experiment_id",
        "source",
        "artifacts",
        "training_configuration",
        "decoding_configuration",
        "checkpoint",
    ):
        if key not in payload:
            errors.append(f"Missing manifest field: {key}")

    source = payload.get("source", {})
    if not isinstance(source, Mapping):
        errors.append("source must be an object")
    else:
        if not source.get("commit"):
            errors.append("source.commit is missing")
        if require_clean_source and source.get("clean_worktree") is not True:
            errors.append("source.clean_worktree must be true")

    checkpoint = payload.get("checkpoint", {})
    if not isinstance(checkpoint, Mapping):
        errors.append("checkpoint must be an object")
    else:
        for key in ("path", "sha256", "epoch"):
            if not checkpoint.get(key):
                errors.append(f"checkpoint.{key} is missing")

    if verify_existing_paths_under is not None:
        root = Path(verify_existing_paths_under)
        records = list(payload.get("artifacts", [])) + list(
            payload.get("predictions", [])
        ) + [payload.get("checkpoint", {})]
        for record in records:
            if not isinstance(record, Mapping) or not record.get("path"):
                continue
            path = root / str(record["path"])
            if not path.exists():
                errors.append(f"Artifact path does not exist: {path}")
                continue
            expected = record.get("sha256")
            actual = sha256_file(path)
            if expected != actual:
                errors.append(f"SHA-256 mismatch for {path}")
    return errors


def capture_environment(prefixes: tuple[str, ...] = ("HBC_", "nnUNet_")) -> dict[str, str]:
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith(prefixes)
    }
