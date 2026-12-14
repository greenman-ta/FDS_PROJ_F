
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
        "study_design",
        "ce_batch_size",
        "ce_dtype",
        "benchmark_batch_size",
        "benchmark_num_fewshot",
        "benchmark_limit",
        "benchmark_seeds",
        "benchmark_tasks",
        "it_dev_targets",
        "it_dev_full_targets",
        "it_test_targets",
        "english_frozen_targets",
        "monitor_every_tokens",
        "checkpoint_every_tokens",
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

    if protocol["study_design"] != "preliminary_controlled_comparison":
        raise ValueError(
            "study_design must be 'preliminary_controlled_comparison'."
        )

    for key in (
        "ce_batch_size",
        "monitor_every_tokens",
        "checkpoint_every_tokens",
    ):
        value = protocol[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")

    if protocol["monitor_every_tokens"] != 50_000_000:
        raise ValueError(
            "monitor_every_tokens must be 50000000."
        )
    if protocol["checkpoint_every_tokens"] != 150_000_000:
        raise ValueError(
            "checkpoint_every_tokens must be 150000000."
        )

    if protocol["ce_dtype"] not in (
        "auto", "float32", "float16", "bfloat16"
    ):
        raise ValueError("Unsupported ce_dtype.")

    coverage = protocol["it_dev_targets"]
    if coverage != "all" and (
        type(coverage) is not int or coverage <= 0
    ):
        raise ValueError("it_dev_targets must be 'all' or positive.")

    if (
        type(protocol["it_dev_full_targets"]) is not int
        or protocol["it_dev_full_targets"] != 2_000_000
    ):
        raise ValueError(
            "it_dev_full_targets must be exactly 2000000."
        )

    if (
        type(protocol["it_test_targets"]) is not int
        or protocol["it_test_targets"] != 5_000_000
    ):
        raise ValueError(
            "it_test_targets must be exactly 5000000."
        )

    if protocol["english_frozen_targets"] != EXPECTED_ENGLISH_TARGETS:
        raise ValueError(
            "English frozen coverage must be exactly 262144 targets."
        )

    #scientific benchmark settings
    if (
        type(protocol["benchmark_batch_size"]) is not int
        or protocol["benchmark_batch_size"] != 8
    ):
        raise ValueError("benchmark_batch_size must be 8.")

    if (
        type(protocol["benchmark_num_fewshot"]) is not int
        or protocol["benchmark_num_fewshot"] != 0
    ):
        raise ValueError("benchmark_num_fewshot must be 0.")

    if protocol["benchmark_limit"] is not None:
        raise ValueError(
            "benchmark_limit must be null for scientific evaluation."
        )

    expected_seeds = {
        "random_seed": 0,
        "numpy_random_seed": 1234,
        "torch_random_seed": 1234,
        "fewshot_random_seed": 1234,
    }

    if protocol["benchmark_seeds"] != expected_seeds:
        raise ValueError("Invalid benchmark_seeds.")

    tasks = protocol["benchmark_tasks"]

    if not isinstance(tasks, dict):
        raise ValueError("benchmark_tasks must be an object.")

    expected_names = {
        "en": {
            "hellaswag",
            "piqa",
            "arc_easy",
            "arc_challenge",
        },
        "it": {
            "hellaswag_ita",
            "arc_easy_ita",
            "arc_challenge_ita",
            "itabench_piqa_it-it",
            *(f"evalita-mp_faq_prompt-{i}" for i in range(1, 7)),
        },
    }

    for language, names in expected_names.items():
        language_tasks = tasks.get(language)

        if (
            not isinstance(language_tasks, list)
            or len(language_tasks) != len(names)
        ):
            raise ValueError(
                f"benchmark_tasks.{language} must contain the complete declared suite."
            )

        actual_names = set()

        for task in language_tasks:
            if not isinstance(task, dict):
                raise ValueError("Invalid benchmark task.")

            required = {
                "task",
                "dataset",
                "revision",
                "split",
                "scoring",
            }

            if not required.issubset(task):
                raise ValueError("Incomplete benchmark task metadata.")

            if (
                not isinstance(task["revision"], str)
                or len(task["revision"]) != 40
                or any(c not in "0123456789abcdef"
                       for c in task["revision"])
            ):
                raise ValueError("Invalid benchmark dataset revision.")

            is_faq = task["task"].startswith("evalita-mp_faq_prompt-")
            if task["split"] not in ({"test_1"} if is_faq else {"validation", "test"}):
                raise ValueError("Invalid benchmark split.")

            if task["scoring"] != (["acc"] if is_faq else ["acc", "acc_norm"]):
                raise ValueError("Invalid benchmark scoring.")

            actual_names.add(task["task"])

        if actual_names != names:
            raise ValueError(
                f"Unexpected benchmark_tasks.{language}."
            )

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
