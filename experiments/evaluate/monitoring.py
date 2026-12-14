import math
from collections.abc import Mapping
from pathlib import Path
from experiments.evaluate.protocol import validate_protocol
import torch

from experiments.evaluate.italian_loss import (
    evaluate_italian_loss,
    italian_validation_files,
)
from scripts.evaluate_loss import SEQUENCES, SEQ_LEN, validation_files
from train import (
    MemmapTokenLoader,
    choose_dtype,
    evaluate,
    load_metadata,
)
from experiments.evaluate.validation_cache import cached_validation_files

def _resolve_dtype(value, device):
    """Convert the protocol dtype into a PyTorch dtype."""
    if value == "auto":
        return choose_dtype("auto", device)

    supported = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }

    if value not in supported:
        raise ValueError(f"Unsupported ce_dtype: {value!r}")

    dtype = supported[value]

    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU monitoring requires float32.")

    return dtype


def evaluate_training_losses(
    model,
    *,
    english_data_dir,
    italian_data_dir,
    protocol,
) -> dict:
    """Evaluate frozen English and Italian dev losses in memory.

    No checkpoint is loaded and no training loader is consumed.
    """

    if not isinstance(protocol, Mapping):
        raise TypeError("protocol must be a mapping.")

    if "english_frozen_targets" in protocol:
        validate_protocol(dict(protocol))

    protocol_id = protocol.get("protocol_id")
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise ValueError("protocol_id must be a non-empty string.")

    batch_size = protocol.get("ce_batch_size", 4)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("ce_batch_size must be a positive integer.")

    device = next(model.parameters()).device
    dtype = _resolve_dtype(protocol.get("ce_dtype", "auto"), device)

    english_data_dir = Path(english_data_dir)
    italian_data_dir = Path(italian_data_dir)

    #validate the frozen English source before starting evaluation
    english_path, english_sha256 = cached_validation_files(
        english_data_dir,
        validation_files,
        "val_l2.bin",
    )

    italian_validated_files = cached_validation_files(
        italian_data_dir,
        italian_validation_files,
        "val_it.bin",
    )

    italian_targets = protocol.get("it_dev_targets")

    if italian_targets == "all":
        metadata = load_metadata(italian_data_dir)
        italian_targets = int(metadata["files"]["val_it.bin"]) - 1
    elif italian_targets is not None:
        if type(italian_targets) is not int or italian_targets < 1:
            raise ValueError(
                "it_dev_targets must be positive, 'all', or None."
            )

    original_modes = {
        module: module.training for module in model.modules()
    }

    cuda_devices = (
        list(range(torch.cuda.device_count()))
        if torch.cuda.is_available()
        else []
    )

    mps_rng_state = None
    if device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
        mps_rng_state = torch.mps.get_rng_state()

    try:
        model.eval()

        with torch.random.fork_rng(devices=cuda_devices):
            with torch.no_grad():
                english_loader = MemmapTokenLoader(
                    path=english_path,
                    batch_size=min(batch_size, SEQUENCES),
                    seq_len=SEQ_LEN,
                    device=device,
                    seed=1387,
                )

                english_loss = evaluate(
                    model=model,
                    loader=english_loader,
                    sequences=SEQUENCES,
                    device=device,
                    dtype=dtype,
                )

                italian_result = evaluate_italian_loss(
                    model=model,
                    data_dir=italian_data_dir,
                    batch_size=batch_size,
                    dtype=dtype,
                    target_count=italian_targets,
                    validated_files=italian_validated_files,
                )

    finally:
        for module, was_training in original_modes.items():
            module.training = was_training

        if mps_rng_state is not None:
            torch.mps.set_rng_state(mps_rng_state)

    if not math.isfinite(english_loss):
        raise ValueError("Non-finite English validation loss.")

    return {
        "en": {
            "language": "en",
            "split": "frozen",
            "loss": english_loss,
            "perplexity": math.exp(english_loss),
            "evaluated_targets": SEQUENCES * SEQ_LEN,
            "data_sha256": english_sha256,
            "protocol_id": protocol_id,
            "full_vocabulary": True,
            "batch_size": min(batch_size, SEQUENCES),
            "dtype": str(dtype),
            "backend": getattr(model.cfg, "loss_backend", None),
        },
        "it": {
            "language": "it",
            "split": "dev",
            "loss": italian_result["loss"],
            "perplexity": italian_result["perplexity"],
            "evaluated_targets": italian_result["evaluated_targets"],
            "data_sha256": italian_result["validation_sha256"],
            "protocol_id": protocol_id,
            "full_vocabulary": True,
            "batch_size": batch_size,
            "dtype": str(dtype),
            "backend": getattr(model.cfg, "loss_backend", None),
        },
    }
