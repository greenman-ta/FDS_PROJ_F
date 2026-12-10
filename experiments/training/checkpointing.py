"""Save checkpoints for MiniPLE continued pretraining."""

import json
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from validation_reference import sha256_file
from dataclasses import asdict


def save_checkpoint_atomically(path: Path, payload: dict) -> None:
    """Write a checkpoint completely before publishing it at its final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_checkpoint_registry(run_dir: Path, registry: dict) -> None:
    """Publish a complete checkpoint registry for the evaluator to read."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "checkpoints.json"
    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=run_dir, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(registry, temporary_file, indent=2)
            temporary_file.write("\n")

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def build_checkpoint_entry(
    run_dir: Path,
    checkpoint_path: Path,
    cpt_metadata: dict,
    *,
    is_final: bool,
) -> dict:
    """Describe a saved permanent checkpoint for the evaluator."""
    return {
        "path": checkpoint_path.relative_to(run_dir).as_posix(),
        "sha256": sha256_file(checkpoint_path),
        "requested_milestone_tokens": cpt_metadata["requested_milestone_tokens"],
        "consumed_tokens": dict(cpt_metadata["consumed_tokens"]),
        "completed_optimizer_steps": cpt_metadata["completed_optimizer_steps"],
        "is_final": is_final,
    }


def publish_permanent_checkpoint(
    run_dir: Path,
    payload: dict,
    *,
    is_final: bool,
) -> Path:
    """Save a permanent checkpoint and add it to the run's registry."""
    metadata = payload["cpt_metadata"]
    if metadata["requested_milestone_tokens"] is None:
        raise ValueError("A permanent checkpoint needs a milestone")

    total = metadata["consumed_tokens"]["total"]
    path = run_dir / "checkpoints" / f"tokens_{total:012d}.pt"
    registry_path = run_dir / "checkpoints.json"
    registry = {
        "schema_version": 1,
        "experiment_id": metadata["experiment_id"],
        "run_id": metadata["run_id"],
        "checkpoints": [],
    }

    if registry_path.exists():
        existing = json.loads(registry_path.read_text(encoding="utf-8"))
        for key in ("schema_version", "experiment_id", "run_id"):
            if existing[key] != registry[key]:
                raise ValueError(f"Checkpoint registry mismatch for {key}")
        registry = existing

    relative_path = path.relative_to(run_dir).as_posix()
    matches = [
        entry for entry in registry["checkpoints"] if entry["path"] == relative_path
    ]
    if len(matches) > 1:
        raise ValueError(f"Duplicate registry entries for {path}")
    if matches and not path.is_file():
        raise FileNotFoundError(f"Registered checkpoint file is missing: {path}")

    if path.exists():
        entry = build_checkpoint_entry(run_dir, path, metadata, is_final=is_final)
        if matches and matches[0] != entry:
            raise ValueError(f"Existing checkpoint disagrees with its registry: {path}")

        saved = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("model_config", "step", "schedule", "cpt_metadata"):
            if saved[key] != payload[key]:
                raise ValueError(f"Existing checkpoint disagrees on {key}: {path}")
        saved_weights = saved["model"]
        current_weights = payload["model"]
        if saved_weights.keys() != current_weights.keys() or any(
            saved_weights[name].dtype != weights.dtype
            or not torch.equal(saved_weights[name], weights.detach().cpu())
            for name, weights in current_weights.items()
        ):
            raise ValueError(f"Existing checkpoint weights differ from replay: {path}")

        if matches:
            return path
    else:
        save_checkpoint_atomically(path, payload)
        entry = build_checkpoint_entry(run_dir, path, metadata, is_final=is_final)
    registry["checkpoints"].append(entry)
    write_checkpoint_registry(run_dir, registry)
    return path

def build_checkpoint_payload(
    model,
    update: dict,
    *,
    tokens_per_step: int,
    run_metadata: dict,
    requested_milestone_tokens: int | None,
) -> dict:
    """Build the model and metadata fields shared by both checkpoint types."""
    completed_steps = update["completed_optimizer_steps"]
    if completed_steps < 1 or tokens_per_step < 1:
        raise ValueError("A training checkpoint needs a completed update and valid schedule")

    return {
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        "step": completed_steps - 1,
        "schedule": {"tokens_per_step": tokens_per_step},
        "cpt_metadata": {
            **run_metadata,
            "schema_version": 1,
            "consumed_tokens": dict(update["consumed_tokens"]),
            "completed_optimizer_steps": completed_steps,
            "requested_milestone_tokens": requested_milestone_tokens,
        },
    }

def save_recovery_checkpoint(
    run_dir: Path,
    payload: dict,
    *,
    optimizer,
    loaders,
    resolved_config: dict,
    event_state: dict,
    scaler=None,
) -> Path:
    """Save the state needed to resume this training run."""
    recovery_payload = {
        **payload,
        "optimizer": optimizer.state_dict(),
        "loader_states": {
            language: loader.state_dict() for language, loader in loaders.items()
        },
        "resolved_config": resolved_config,
        "event_state": event_state,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }

    model_device = next(iter(payload["model"].values())).device
    if model_device.type == "cuda":
        recovery_payload["cuda_rng"] = torch.cuda.get_rng_state(model_device)

    path = run_dir / "checkpoints" / "latest.pt"
    save_checkpoint_atomically(path, recovery_payload)
    return path


def restore_recovery_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    loaders,
    resolved_config: dict,
    run_metadata: dict,
    scaler=None,
) -> tuple[dict, int, dict]:
    """Restore a trusted recovery checkpoint for the same training run."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    metadata = saved["cpt_metadata"]
    if saved["resolved_config"] != resolved_config:
        raise ValueError("Recovery checkpoint configuration does not match this run")
    for key, expected in run_metadata.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Recovery checkpoint metadata mismatch for {key}")
    if saved["model_config"] != asdict(model.cfg):
        raise ValueError("Recovery checkpoint model configuration does not match")
    if set(saved["loader_states"]) != set(loaders):
        raise ValueError("Recovery checkpoint has different language loaders")
    if (saved["scaler"] is None) != (scaler is None):
        raise ValueError("Recovery checkpoint gradient scaler does not match")

    counts = dict(metadata["consumed_tokens"])
    completed_steps = metadata["completed_optimizer_steps"]
    if counts["total"] != counts["it"] + counts["en"]:
        raise ValueError("Recovery checkpoint token counts do not add up")
    if saved["step"] + 1 != completed_steps:
        raise ValueError("Recovery checkpoint step counts do not match")
    for language, loader_state in saved["loader_states"].items():
        if loader_state["pos"] != counts[language]:
            raise ValueError(f"Recovery loader position mismatch for {language}")

    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    for language, loader in loaders.items():
        loader.load_state_dict(saved["loader_states"][language])
    if scaler is not None:
        scaler.load_state_dict(saved["scaler"])

    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], device)

    return counts, completed_steps, saved["event_state"]