"""Load the starting MiniPLE model for continued pretraining."""

from pathlib import Path

import torch

from model import MiniPLE, MiniPLEConfig
from validation_reference import sha256_file


def load_initial_model(
    checkpoint_path: Path,
    *,
    expected_sha256: str,
) -> MiniPLE:
    """Verify a trusted starting checkpoint and load its model on CPU."""
    if sha256_file(checkpoint_path) != expected_sha256:
        raise ValueError(f"Starting checkpoint SHA-256 mismatch: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = MiniPLEConfig.from_checkpoint(state["model_config"])

    if config.vocab_size != 32_768 or config.max_seq_len != 2_048:
        raise ValueError("MiniPLE CPT requires vocabulary 32768 and context 2048")

    model = MiniPLE(config)
    model.load_state_dict(state["model"], strict=True)
    return model