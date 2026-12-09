import math
import torch
from pathlib import Path
import numpy as np
from scripts.evaluate_loss import SEQUENCES, SEQ_LEN
from train import (
    MemmapTokenLoader,
    autocast_context,
    choose_device,
    choose_dtype,
    evaluate,
    load_metadata,
    sha256_file,
)

from validation_reference import (TOKENIZER_SHA256,verify_tokenizer_reference,)
from model import MiniPLE, MiniPLEConfig


def italian_validation_files(
    data_dir: Path,
    split: str = "dev",
) -> tuple[Path, str]:
    """Validate an Italian dev or test token file."""

    if split not in {"dev", "test"}:
        raise ValueError(f"Unsupported Italian split: {split}")

    data_dir = Path(data_dir)
    metadata = load_metadata(data_dir)

    tokenizer_sha256 = verify_tokenizer_reference(
        data_dir / "tokenizer.json"
    )

    if metadata["tokenizer"]["sha256"] != tokenizer_sha256:
        raise ValueError("Tokenizer metadata does not match the file.")

    if metadata["packing"]["dtype"] != "uint16":
        raise ValueError("Expected uint16 token files.")

    filename = "val_it.bin" if split == "dev" else "test_it.bin"
    path = data_dir / filename

    tokens = int(metadata["files"][filename])

    if tokens < 2:
        raise ValueError(f"Italian {split} split is too short.")

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size != tokens * 2:
        raise ValueError(
            f"Italian {split} file size does not match metadata."
        )

    validation_sha256 = sha256_file(path)

    if validation_sha256 != metadata["file_sha256"][filename]:
        raise ValueError(
            f"Italian {split} hash does not match metadata."
        )

    return path, validation_sha256



def evaluate_italian_loss(
    model,
    data_dir: Path,
    batch_size: int = 4,
    dtype: torch.dtype | None = None,
    target_count: int | None = None,
    validated_files: tuple[Path, str] | None = None,
    split: str = "dev",
) -> dict:
    """Evaluate Italian CE over a configurable number of next-token targets."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if model.cfg.vocab_size != 32768 or model.cfg.max_seq_len != SEQ_LEN:
        raise ValueError("Expected vocabulary 32768 and context 2048.")

    if split not in {"dev", "test"}:
        raise ValueError(f"Unsupported Italian split: {split}")

    if split == "test" and target_count is None:
        raise ValueError(
            "Italian test evaluation requires explicit target_count."
        )

    filename = "val_it.bin" if split == "dev" else "test_it.bin"

    validation_path, validation_sha256 = (
        italian_validation_files(data_dir, split=split)
        if validated_files is None
        else validated_files
    )

    if validated_files is not None:
        expected_path = Path(data_dir).resolve() / filename
        if Path(validation_path).resolve() != expected_path:
            raise ValueError(
                "Validated file does not match the requested split."
            )

    metadata = load_metadata(Path(data_dir))
    available_tokens = int(metadata["files"][filename])

    targets = (
        SEQUENCES * SEQ_LEN
        if target_count is None
        else target_count
    )

    if not isinstance(targets, int) or isinstance(targets, bool) or targets < 1:
        raise ValueError("target_count must be a positive integer.")

    if targets + 1 > available_tokens:
        raise ValueError(
            f"Requested {targets} targets, but only "
            f"{available_tokens - 1} are available."
        )

    device = next(model.parameters()).device
    if dtype is None:
        dtype = choose_dtype("auto", device)

    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU evaluation requires float32.")

    full_sequences, remainder = divmod(targets, SEQ_LEN)

    weighted_loss = 0.0
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            if full_sequences:
                loader = MemmapTokenLoader(
                    path=validation_path,
                    batch_size=min(batch_size, full_sequences),
                    seq_len=SEQ_LEN,
                    device=device,
                    seed=1387,
                )

                full_loss = evaluate(
                    model=model,
                    loader=loader,
                    sequences=full_sequences,
                    device=device,
                    dtype=dtype,
                )

                weighted_loss += full_loss * full_sequences * SEQ_LEN

            if remainder:
                offset_tokens = full_sequences * SEQ_LEN

                chunk = np.memmap(
                    validation_path,
                    dtype=np.uint16,
                    mode="r",
                    offset=offset_tokens * 2,
                    shape=(remainder + 1,),
                )

                tokens = torch.from_numpy(
                    np.array(chunk, dtype=np.int64, copy=True)
                ).to(device)

                x = tokens[:-1].unsqueeze(0)
                y = tokens[1:].unsqueeze(0)

                with autocast_context(device, dtype):
                    partial_loss = model(x, y)

                weighted_loss += float(partial_loss.detach()) * remainder

    finally:
        model.train(was_training)

    loss = weighted_loss / targets

    if not math.isfinite(loss):
        raise ValueError("Non-finite Italian validation loss.")

    return {
        "split": split,
        "loss": loss,
        "perplexity": math.exp(loss),
        "full_vocabulary": True,
        "sequences": full_sequences + int(remainder > 0),
        "sequence_length": SEQ_LEN,
        "validation_tokens": targets,
        "evaluated_targets": targets,
        "validation_sha256": validation_sha256,
        "batch_size": min(batch_size, max(1, full_sequences)),
        "device": str(device),
        "dtype": str(dtype),
    }


def evaluate_italian_checkpoint(
    checkpoint: Path,
    data_dir: Path,
    batch_size: int = 4,
    device_spec: str = "auto",
    dtype_spec: str = "auto",
    target_count: int | None = None,
    split: str = "dev",
) -> dict:
    """Load a trusted checkpoint and evaluate Italian validation loss."""
    checkpoint = Path(checkpoint).expanduser().resolve()

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if dtype_spec not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError("Unsupported dtype.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)


    if split not in {"dev", "test"}:
        raise ValueError(f"Unsupported Italian split: {split}")

    if split == "test" and target_count is None:
        raise ValueError(
            "Italian test evaluation requires explicit target_count."
        )

    validated_files = italian_validation_files(data_dir, split=split)

    metadata = load_metadata(Path(data_dir))
    filename = "val_it.bin" if split == "dev" else "test_it.bin"
    available_targets = int(metadata["files"][filename]) - 1

    requested_targets = (
        SEQUENCES * SEQ_LEN
        if target_count is None
        else target_count
    )

    if (
        not isinstance(requested_targets, int)
        or isinstance(requested_targets, bool)
        or requested_targets < 1
        or requested_targets > available_targets
    ):
        raise ValueError(
            f"Invalid target coverage for Italian {split}: "
            f"requested {requested_targets}, available {available_targets}"
        )
    checkpoint_sha256 = sha256_file(checkpoint)

    device = choose_device(device_spec)
    dtype = choose_dtype(dtype_spec, device)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU evaluation requires float32.")

    torch.set_float32_matmul_precision("high")

    # Only load instructor or self-produced checkpoints.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = MiniPLEConfig.from_checkpoint(state["model_config"])

    if config.vocab_size != 32768 or config.max_seq_len != SEQ_LEN:
        raise ValueError("Expected vocabulary 32768 and context 2048.")

    config.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    config.loss_backend = "liger" if device.type == "cuda" else "chunked"
    config.gradient_checkpointing = False

    model = MiniPLE(config)
    model.load_state_dict(state["model"], strict=True)
    completed_steps = int(state["step"]) + 1
    del state

    model.to(device).eval()

    report = evaluate_italian_loss(
        model=model,
        data_dir=data_dir,
        batch_size=batch_size,
        dtype=dtype,
        target_count=requested_targets,
        validated_files=validated_files,
        split=split,
    )
    report.update({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "step": completed_steps,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "torch_version": torch.__version__,
        "attention_backend": config.attn_backend,
        "loss_backend": config.loss_backend,
    })
    return report