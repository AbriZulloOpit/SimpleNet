#!/usr/bin/env python3
"""Launch reproducible SimpleNet experiments from YAML configuration."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TRAINING_OPERATION = "train"
TEST_OPERATION = "test"


class ExperimentError(RuntimeError):
    """Raised when an experiment cannot be safely launched."""


def _required(mapping: dict[str, Any], path: str) -> Any:
    current: Any = mapping
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ExperimentError(f"Missing required configuration field: {path}")
        current = current[part]
    if current is None or current == "":
        raise ExperimentError(f"Configuration field cannot be empty: {path}")
    return current


def load_experiment(
    config_path: str | Path, repository_root: Path = REPOSITORY_ROOT
) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = repository_root / path
    path = path.resolve()
    if not path.is_file():
        raise ExperimentError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ExperimentError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ExperimentError("Experiment configuration must be a YAML mapping")

    required_fields = (
        "version",
        "name",
        "dataset.path",
        "dataset.variant",
        "dataset.loader",
        "run.project",
        "run.group",
        "run.name",
        "run.seed",
        "run.gpu",
        "run.results_path",
        "training.batch_size",
        "training.imagesize",
        "model.backbone",
        "model.layers",
        "model.pretrain_embed_dimension",
        "model.target_embed_dimension",
        "model.patchsize",
        "model.meta_epochs",
        "model.embedding_size",
        "model.gan_epochs",
        "model.noise_std",
        "model.dsc_hidden",
        "model.dsc_layers",
        "model.dsc_margin",
        "model.pre_proj",
    )
    for field in required_fields:
        _required(config, field)

    if config["version"] != 1:
        raise ExperimentError(
            f"Unsupported configuration version {config['version']!r}; expected 1"
        )
    if not isinstance(config["model"]["layers"], list) or not config["model"]["layers"]:
        raise ExperimentError("model.layers must be a non-empty list")
    if config["training"]["imagesize"] <= 0 or config["training"]["batch_size"] <= 0:
        raise ExperimentError("training.imagesize and training.batch_size must be positive")

    dataset_path = Path(config["dataset"]["path"])
    if not dataset_path.is_absolute():
        dataset_path = repository_root / dataset_path
    dataset_path = dataset_path.resolve()
    variant_path = dataset_path / str(config["dataset"]["variant"])
    required_dataset_dirs = (variant_path / "train" / "good", variant_path / "test")
    missing_dirs = [item for item in required_dataset_dirs if not item.is_dir()]
    if missing_dirs:
        missing = ", ".join(str(item) for item in missing_dirs)
        raise ExperimentError(f"Dataset directories not found: {missing}")

    resolved = json.loads(json.dumps(config))
    resolved["dataset"]["path"] = str(dataset_path)
    resolved["_metadata"] = {
        "config_path": str(path),
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return resolved


def dataset_name(config: dict[str, Any]) -> str:
    return f"{config['dataset']['loader']}_{config['dataset']['variant']}"


def run_name(config: dict[str, Any], operation: str) -> str:
    training_name = str(config["run"]["name"])
    if operation == TEST_OPERATION:
        return str(config.get("evaluation", {}).get("run_name", f"{training_name}-test"))
    return training_name


def run_directory(
    config: dict[str, Any], operation: str, repository_root: Path = REPOSITORY_ROOT
) -> Path:
    results_path = Path(config["run"]["results_path"])
    if not results_path.is_absolute():
        results_path = repository_root / results_path
    return (
        results_path.resolve()
        / str(config["run"]["project"])
        / str(config["run"]["group"])
        / run_name(config, operation)
    )


def checkpoint_path(
    config: dict[str, Any], operation: str, repository_root: Path = REPOSITORY_ROOT
) -> Path:
    return (
        run_directory(config, operation, repository_root)
        / "models"
        / "0"
        / dataset_name(config)
        / "ckpt.pth"
    )


def build_command(
    operation: str,
    config: dict[str, Any],
    repository_root: Path = REPOSITORY_ROOT,
    python_executable: str = sys.executable,
) -> list[str]:
    if operation not in {TRAINING_OPERATION, TEST_OPERATION}:
        raise ExperimentError(f"Unsupported operation: {operation}")

    command = [
        python_executable,
        str(repository_root / "main.py"),
        "--gpu",
        str(config["run"]["gpu"]),
        "--seed",
        str(config["run"]["seed"]),
        "--log_group",
        str(config["run"]["group"]),
        "--log_project",
        str(config["run"]["project"]),
        "--results_path",
        str(run_directory(config, operation, repository_root).parents[2]),
        "--run_name",
        run_name(config, operation),
    ]
    if operation == TEST_OPERATION:
        command.append("--test")
        if config.get("evaluation", {}).get("save_segmentation_images", True):
            command.append("--save_segmentation_images")

    model = config["model"]
    command.extend(["net", "-b", str(model["backbone"])])
    for layer in model["layers"]:
        command.extend(["-le", str(layer)])
    for key in (
        "pretrain_embed_dimension",
        "target_embed_dimension",
        "patchsize",
        "meta_epochs",
        "embedding_size",
        "gan_epochs",
        "noise_std",
        "dsc_hidden",
        "dsc_layers",
        "dsc_margin",
        "pre_proj",
    ):
        command.extend([f"--{key}", str(model[key])])

    training = config["training"]
    command.extend(
        [
            "dataset",
            "--batch_size",
            str(training["batch_size"]),
            "--num_workers",
            str(training.get("num_workers", 2)),
        ]
    )
    if "resize" in training:
        command.extend(["--resize", str(training["resize"])])
    command.extend(
        [
            "--imagesize",
            str(training["imagesize"]),
            "-d",
            str(config["dataset"]["variant"]),
            str(config["dataset"]["loader"]),
            str(config["dataset"]["path"]),
        ]
    )
    return command


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_dataset(dataset_path: str | Path) -> dict[str, Any]:
    root = Path(dataset_path)
    digest = hashlib.sha256()
    file_count = 0
    total_size = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        stat = path.stat()
        digest.update(relative.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
        file_count += 1
        total_size += stat.st_size
    return {
        "algorithm": "sha256-path-size-mtime-ns",
        "sha256": digest.hexdigest(),
        "file_count": file_count,
        "total_bytes": total_size,
    }


def checkpoint_metadata(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def git_metadata(repository_root: Path) -> dict[str, Any]:
    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    status = git("status", "--short")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status": status.splitlines() if status else [],
    }


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("click", "numpy", "torch", "torchvision", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def create_manifest(
    operation: str,
    config: dict[str, Any],
    command: list[str],
    repository_root: Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    config_for_hash = {
        key: value for key, value in config.items() if key != "_metadata"
    }
    canonical_config = json.dumps(
        config_for_hash, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    output_path = run_directory(config, operation, repository_root)
    return {
        "schema_version": 1,
        "operation": operation,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "experiment": {
            "name": config["name"],
            "config_path": config["_metadata"]["config_path"],
            "source_config_sha256": config["_metadata"]["config_sha256"],
            "resolved_config_sha256": hashlib.sha256(canonical_config).hexdigest(),
            "resolved_config": config_for_hash,
        },
        "command": command,
        "command_display": shlex.join(command),
        "output_directory": str(output_path),
        "dataset": {
            "path": config["dataset"]["path"],
            "variant_path": str(
                Path(config["dataset"]["path"]) / config["dataset"]["variant"]
            ),
            "fingerprint": fingerprint_dataset(
                Path(config["dataset"]["path"]) / config["dataset"]["variant"]
            ),
        },
        "git": git_metadata(repository_root),
        "environment": {
            "python": platform.python_version(),
            "executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "checkpoints": {},
    }


def prepare_checkpoints(
    operation: str,
    config: dict[str, Any],
    repository_root: Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    target = checkpoint_path(config, operation, repository_root)
    if operation == TRAINING_OPERATION:
        if target.exists():
            raise ExperimentError(
                f"Training checkpoint already exists: {target}. "
                "Use a new run.name; automatic resume is intentionally disabled."
            )
        return {"target": str(target), "source": None}

    source = checkpoint_path(config, TRAINING_OPERATION, repository_root)
    if not source.is_file():
        raise ExperimentError(
            f"Training checkpoint required for evaluation was not found: {source}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return {"target": str(target), "source": str(source)}


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def launch(
    operation: str,
    config: dict[str, Any],
    repository_root: Path = REPOSITORY_ROOT,
    dry_run: bool = False,
) -> int:
    command = build_command(operation, config, repository_root)
    if dry_run:
        print(shlex.join(command))
        return 0

    checkpoints = prepare_checkpoints(operation, config, repository_root)
    output_path = run_directory(config, operation, repository_root)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest = create_manifest(operation, config, command, repository_root)
    attempt = manifest["started_at"].replace(":", "-")
    manifest_path = output_path / f"run-manifest-{operation}-{attempt}.json"
    manifest["checkpoints"]["declared"] = checkpoints
    if checkpoints["source"]:
        manifest["checkpoints"]["source"] = checkpoint_metadata(
            Path(checkpoints["source"])
        )
    write_manifest(manifest_path, manifest)

    try:
        result = subprocess.run(command, cwd=repository_root, check=False)
        manifest["status"] = "completed" if result.returncode == 0 else "failed"
        manifest["exit_code"] = result.returncode
    except OSError as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        result_code = 1
    else:
        result_code = result.returncode
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        target_checkpoint = checkpoint_metadata(Path(checkpoints["target"]))
        if target_checkpoint:
            manifest["checkpoints"]["target"] = target_checkpoint
        write_manifest(manifest_path, manifest)

    return result_code


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a versioned SimpleNet experiment."
    )
    parser.add_argument("operation", choices=(TRAINING_OPERATION, TEST_OPERATION))
    parser.add_argument("config", help="Path to an experiment YAML file.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without checking or creating run artefacts.",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    args = parse_args(arguments)
    try:
        config = load_experiment(args.config)
        return launch(args.operation, config, dry_run=args.dry_run)
    except ExperimentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
