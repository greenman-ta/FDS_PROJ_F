import json
from pathlib import Path
from experiments.evaluate.evaluation import evaluate_losses
from experiments.evaluate.protocol import load_protocol
from train import load_metadata

DTYPE_MAP = {
    "auto": "auto",
    "float32": "fp32",
    "float16": "fp16",
    "bfloat16": "bf16",
}


def normalize_loss_report(report, language):
    if language not in {"en", "it"}:
        raise ValueError(f"Unsupported language: {language}")
    if not isinstance(report, dict):
        raise ValueError(f"Invalid {language} scorer report")

    normalized = dict(report)
    try:
        data_hash = report["validation_sha256"]
        targets = (
            report["evaluated_targets"]
            if language == "it"
            else report["validation_tokens"]
        )
    except KeyError as exc:
        raise ValueError(
            f"Missing {language} scorer field: {exc.args[0]}"
        ) from exc

    if not isinstance(data_hash, str) or not data_hash.strip():
        raise ValueError(f"Invalid {language} validation hash")

    if (
        not isinstance(targets, int)
        or isinstance(targets, bool)
        or targets <= 0
    ):
        raise ValueError(f"Invalid {language} evaluated targets")

    normalized["data_sha256"] = data_hash
    normalized["evaluated_targets"] = targets
    normalized["language"] = language
    normalized["split"] = "frozen" if language == "en" else "dev"

    return normalized


def classify_target_coverage(report, expected_targets):
    """Mark a normalized loss report as full or partial."""

    actual_targets = report["evaluated_targets"]

    if (
        type(expected_targets) is not int
        or expected_targets <= 0
    ):
        raise ValueError("Invalid expected full coverage.")

    if (
        type(actual_targets) is not int
        or actual_targets <= 0
    ):
        raise ValueError("Invalid evaluated target count.")

    if actual_targets > expected_targets:
        raise ValueError(
            f"Evaluated {actual_targets} targets, "
            f"but full coverage is {expected_targets}."
        )

    classified = dict(report)
    classified["expected_full_targets"] = expected_targets
    classified["coverage"] = (
        "full"
        if actual_targets == expected_targets
        else "partial"
    )

    return classified

def resolve_italian_targets(protocol, italian_data_dir):
    """Resolve the protocol's Italian dev coverage."""
    coverage = protocol["it_dev_targets"]

    if coverage == "all":
        metadata = load_metadata(Path(italian_data_dir))
        available_tokens = int(metadata["files"]["val_it.bin"])
        targets = available_tokens - 1
    else:
        targets = coverage

    if targets < 1:
        raise ValueError("No Italian validation targets available.")

    return targets


def evaluate_checkpoints(
    checkpoints,
    *,
    english_data_dir,
    italian_data_dir,
    output_root,
    protocol_path=None,
):
    protocol = (
        load_protocol()
        if protocol_path is None
        else load_protocol(protocol_path)
    )

    english_data_dir = Path(english_data_dir).resolve()
    italian_data_dir = Path(italian_data_dir).resolve()
    output_root = Path(output_root).resolve()

    if not checkpoints:
        raise ValueError("No checkpoints specified.")

    #validate all inputs
    checkpoint_paths = {}
    for name, checkpoint in checkpoints.items():
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or not all(c.isalnum() or c in "_-" for c in name)
        ):
            raise ValueError(f"Invalid checkpoint name: {name!r}")

        path = Path(checkpoint).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        checkpoint_paths[name] = path

    targets = resolve_italian_targets(protocol, italian_data_dir)

    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_root}"
        )

    output_root.mkdir(parents=True)

    results = {}

    for name, checkpoint in checkpoint_paths.items():
        run_dir = output_root / name
        run_dir.mkdir()

        report = evaluate_losses(
            checkpoint=checkpoint,
            english_data_dir=english_data_dir,
            italian_data_dir=italian_data_dir,
            output_dir=run_dir,
            batch_size=protocol["ce_batch_size"],
            device_spec="auto",
            dtype_spec=DTYPE_MAP[protocol["ce_dtype"]],
            italian_target_count=targets,
        )

        en_report = normalize_loss_report(report["en"], "en")
        it_report = normalize_loss_report(report["it"], "it")

        en_report = classify_target_coverage(
            en_report,
            protocol["english_frozen_targets"],
        )

        it_report = classify_target_coverage(
            it_report,
            protocol["it_dev_full_targets"],
        )

        results[name] = {
            "checkpoint": str(checkpoint),
            "protocol_id": protocol["protocol_id"],
            "en": en_report,
            "it": it_report,
        }

        (run_dir / "result.json").write_text(
            json.dumps(results[name], indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    (output_root / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return results
