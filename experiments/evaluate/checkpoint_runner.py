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

        results[name] = {
            "checkpoint": str(checkpoint),
            "protocol_id": protocol["protocol_id"],
            "en": report["en"],
            "it": report["it"],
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
