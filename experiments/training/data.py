"""Read prepared token data for continued pretraining."""
import json
from pathlib import Path
import numpy as np
import torch

from validation_reference import sha256_file, verify_tokenizer_reference
from train import MemmapTokenLoader


class BoundedTokenLoader(MemmapTokenLoader):
    """Reuse the original batch reader and stop when the data runs out."""

    def next_batch(
        self,
        return_cpu_targets: bool = False,
        batch_size: int | None = None,
    ):
        size = self.batch_size if batch_size is None else batch_size
        if not 0 < size <= self.batch_size:
            raise ValueError(
                "batch_size must be between 1 and the loader's configured batch size"
            )

        required_ids = size * self.seq_len + 1
        if self.pos + required_ids > len(self.tokens):
            raise EOFError(
                f"Token stream exhausted at position {self.pos}: "
                f"need {required_ids} stored IDs, "
                f"have {len(self.tokens) - self.pos}"
            )

        return super().next_batch(
            return_cpu_targets=return_cpu_targets,
            batch_size=size,
        )

    def next_short_sequence(
        self, target_count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read one shorter sequence with exactly the requested target count."""
        if not 0 < target_count < self.seq_len:
            raise ValueError("A short sequence needs between 1 and seq_len - 1 targets")

        end = self.pos + target_count + 1
        if end > len(self.tokens):
            raise EOFError(f"Not enough token IDs for a short sequence at {self.pos}")

        ids = np.array(self.tokens[self.pos:end], dtype=np.int64, copy=True)
        chunk = torch.from_numpy(ids).to(self.device)
        self.pos += target_count
        return chunk[:-1].unsqueeze(0), chunk[1:].unsqueeze(0)

def validate_training_file(token_dir: Path, required_targets: int) -> Path:
    """Verify one prepared training stream and return its binary path."""
    metadata = json.loads(
        (token_dir / "metadata.json").read_text(encoding="utf-8")
    )

    packing = metadata["packing"]
    if packing["dtype"] != "uint16" or packing["extra_next_token_label"] is not True:
        raise ValueError(f"Unexpected token packing in {token_dir}")

    tokenizer = metadata["tokenizer"]
    tokenizer_hash = verify_tokenizer_reference(token_dir / tokenizer["local_file"])
    if tokenizer_hash != tokenizer["sha256"]:
        raise ValueError(f"Tokenizer hash mismatch in {token_dir}")

    filename = metadata["split_files"]["train"]
    path = token_dir / filename
    declared_targets = metadata["requested_tokens"]["train"]
    expected_bytes = (declared_targets + 1) * 2

    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Training file size disagrees with metadata: {path}")
    if declared_targets < required_targets:
        raise ValueError(
            f"{path} has {declared_targets:,} targets, "
            f"but the run needs {required_targets:,}"
        )
    if sha256_file(path) != metadata["file_sha256"][filename]:
        raise ValueError(f"Training file SHA-256 mismatch: {path}")

    return path

def language_for_full_batch(
    batch_index: int,
    *,
    include_english: bool,
) -> str:
    """Choose the language for a zero-based, full-sized training batch."""
    if batch_index < 0:
        raise ValueError("batch_index must be nonnegative")

    if include_english and batch_index % 4 == 3:
        return "en"
    return "it"