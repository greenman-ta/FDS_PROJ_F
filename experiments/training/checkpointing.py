"""Save checkpoints for MiniPLE continued pretraining."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from validation_reference import sha256_file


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