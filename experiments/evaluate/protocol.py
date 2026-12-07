
"""Load and validate the Track F evaluation protocol."""

import json
from pathlib import Path


DEFAULT_PROTOCOL_PATH = (
    Path(__file__).parent / "configs" / "evaluation_protocol.json"
)

EXPECTED_ENGLISH_TARGETS = 128 * 2048


def validate_protocol(protocol: dict) -> dict:
    """Validate the configuration used for reproducible evaluation."""
    if not isinstance(protocol, dict):
        raise TypeError("Protocol must be a dictionary.")

    required_fields = (
        "protocol_id",
        "ce_batch_size",
        "ce_dtype",
        "it_dev_targets",
        "english_frozen_targets",
        "monitor_every_tokens",
        "checkpoint_every_tokens",
        "checkpoint_selection",
        "evaluation",
    )

    missing = [key for key in required_fields if key not in protocol]
    if missing:
        raise ValueError(f"Missing protocol fields: {missing}")

    if (
        not isinstance(protocol["protocol_id"], str)
        or not protocol["protocol_id"].strip()
    ):
        raise ValueError("protocol_id must be a non-empty string.")

    for key in (
        "ce_batch_size",
        "monitor_every_tokens",
        "checkpoint_every_tokens",
    ):
        value = protocol[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")

    if protocol["ce_dtype"] not in (
        "auto", "float32", "float16", "bfloat16"
    ):
        raise ValueError("Unsupported ce_dtype.")

    coverage = protocol["it_dev_targets"]
    if coverage != "all" and (
        type(coverage) is not int or coverage <= 0
    ):
        raise ValueError("it_dev_targets must be 'all' or positive.")

    if protocol["english_frozen_targets"] != EXPECTED_ENGLISH_TARGETS:
        raise ValueError(
            "English frozen coverage must be exactly 262144 targets."
        )

    selection = protocol["checkpoint_selection"]
    if not isinstance(selection, dict):
        raise ValueError("checkpoint_selection must be an object.")

    if selection.get("metric") != "it_dev_loss":
        raise ValueError("Checkpoint selection must use it_dev_loss.")

    if selection.get("mode") != "min":
        raise ValueError("Checkpoint selection must minimize dev loss.")

    evaluation = protocol["evaluation"]
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation must be an object.")

    for key in (
        "baseline",
        "run_a",
        "run_b",
        "italian_test_only_at_final_evaluation",
    ):
        if type(evaluation.get(key)) is not bool:
            raise ValueError(f"evaluation.{key} must be boolean.")

    return protocol


def load_protocol(path: Path = DEFAULT_PROTOCOL_PATH) -> dict:
    """Read the protocol JSON file and validate its contents."""
    with Path(path).open("r", encoding="utf-8") as file:
        protocol = json.load(file)

    return validate_protocol(protocol)
