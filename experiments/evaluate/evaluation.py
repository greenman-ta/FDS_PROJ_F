import json
import subprocess
import sys
from pathlib import Path

from experiments.evaluate.italian_benchmarks import evaluate_italian
from validation_reference import (sha256_file, verify_tokenizer_reference)

from lm_eval.utils import make_table

import time
import traceback
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone

import platform
import torch
from importlib.metadata import version

from experiments.evaluate.italian_loss import (
    evaluate_italian_checkpoint,
    italian_validation_files,
)

from scripts.evaluate_loss import validation_files, SEQUENCES, SEQ_LEN
from experiments.evaluate.protocol import load_protocol
import math

REPO_ROOT = Path(__file__).resolve().parents[2]

def format_results(report: dict) -> str:
    table_data = dict(report.get("raw_results", report))

    table_data.setdefault("versions", {})

    if report.get("zero_shot"):
        table_data["n-shot"] = {
            task: 0
            for task in table_data["results"]
        }

    return make_table(table_data)

@contextmanager
def track_run(output_dir: Path, metadata: dict):
    """Record run status, elapsed time and handled failures."""
    path = output_dir / "run.json"
    started = time.perf_counter()

    state = {
        **metadata,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    def save_state():
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    save_state()

    try:
        yield
    except BaseException as error:
        state["status"] = (
            "interrupted"
            if isinstance(error, KeyboardInterrupt)
            else "failed"
        )
        state["error_type"] = type(error).__name__
        state["error"] = str(error)
        state["traceback"] = traceback.format_exc()
        raise
    else:
        state["status"] = "completed"
    finally:
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        state["elapsed_seconds"] = time.perf_counter() - started
        save_state()

def evaluate_losses(
    checkpoint: Path,
    english_data_dir: Path,
    italian_data_dir: Path,
    output_dir: Path,
    batch_size: int = 4,
    device_spec: str = "auto",
    dtype_spec: str = "auto",
    italian_target_count: int | None = None,
    italian_split: str = "dev",
) -> dict:
    """Evaluate English and Italian loss with matching execution settings."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if italian_split not in {"dev", "test"}:
        raise ValueError(f"Unsupported Italian split: {italian_split}")

    if italian_split == "test" and italian_target_count is None:
        raise ValueError(
            "Italian test evaluation requires explicit target_count."
        )

    italian_stem = (
        "italian_loss"
        if italian_split == "dev"
        else "italian_test_loss"
    )

    validation_files(english_data_dir)
    italian_validation_files(
        italian_data_dir, split=italian_split
    )

    english_path = output_dir / "english_loss.json"

    command = [
        sys.executable,
        "-m", "scripts.evaluate_loss",
        "--checkpoint", str(checkpoint),
        "--data-dir", str(english_data_dir),
        "--out", str(english_path),
        "--batch-size", str(batch_size),
        "--device", device_spec,
        "--dtype", dtype_spec,
    ]

    print("English loss evaluation in progress...", flush=True)

    with (output_dir / "english_loss.log").open(
        "w", encoding="utf-8"
    ) as log:
        subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    english_report = json.loads(
        english_path.read_text(encoding="utf-8")
    )

    print("Italian loss evaluation in progress...", flush=True)

    with (output_dir / f"{italian_stem}.log").open(
        "w", encoding="utf-8"
    ) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                italian_report = evaluate_italian_checkpoint(
                    checkpoint=checkpoint,
                    data_dir=italian_data_dir,
                    batch_size=batch_size,
                    device_spec=device_spec,
                    dtype_spec=dtype_spec,
                    target_count=italian_target_count,
                    split=italian_split,
                )
            except BaseException:
                traceback.print_exc()
                raise

    (output_dir / f"{italian_stem}.json").write_text(
        json.dumps(italian_report, indent=2) + "\n",
        encoding="utf-8",
    )

    return {"en": english_report, "it": italian_report}

def evaluate_italian_test(
    checkpoint: Path,
    italian_data_dir: Path,
    output_dir: Path,
    target_count: int,
    batch_size: int = 4,
    device_spec: str = "auto",
    dtype_spec: str = "auto",
) -> dict:
    """Evaluate an explicitly selected checkpoint on Italian test data."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if (
        not isinstance(target_count, int)
        or isinstance(target_count, bool)
        or target_count < 1
    ):
        raise ValueError("target_count must be a positive integer.")

    checkpoint = Path(checkpoint).expanduser().resolve()
    italian_data_dir = Path(italian_data_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    # The test holdout must be validated before loading the model.
    italian_validation_files(italian_data_dir, split="test")

    metadata_path = italian_data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)


    #every Italian test evaluation must have a fresh attempt directory
    #never overwrite previous logs or successful results
    if output_dir.exists():
        raise FileExistsError(
            f"Italian test output directory already exists: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)


    report_path = output_dir / "italian_test_loss.json"
    log_path = output_dir / "italian_test_loss.log"

    run_metadata = {
        "run_id": output_dir.name,
        "evaluation_kind": "italian_test_only",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "italian_data_dir": str(italian_data_dir),
        "language": "it",
        "split": "test",
        "requested_targets": target_count,
        "batch_size": batch_size,
        "loss_device": device_spec,
        "loss_dtype": dtype_spec,
    }

    with track_run(output_dir, run_metadata):
        print(
            "Italian TEST loss evaluation in progress...",
            flush=True,
        )

        with log_path.open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    report = evaluate_italian_checkpoint(
                        checkpoint=checkpoint,
                        data_dir=italian_data_dir,
                        batch_size=batch_size,
                        device_spec=device_spec,
                        dtype_spec=dtype_spec,
                        target_count=target_count,
                        split="test",
                    )
                except BaseException:
                    traceback.print_exc()
                    raise
        report = {
            **report,
            "run_id": output_dir.name,
            "evaluation_kind": "italian_test_only",
            "language": "it",
            "split": "test",
            "requested_targets": target_count,
            "italian_data_dir": str(italian_data_dir),
        }

        required_fields = (
            "checkpoint_sha256",
            "tokenizer_sha256",
            "validation_sha256",
            "evaluated_targets",
            "device",
            "dtype",
            "attention_backend",
            "loss_backend",
        )

        missing = [
            field for field in required_fields
            if report.get(field) is None
        ]
        if missing:
            raise ValueError(
                "Incomplete Italian test result: "
                + ", ".join(missing)
            )
        if report["checkpoint_sha256"] != run_metadata["checkpoint_sha256"]:
            raise ValueError(
                "Italian test checkpoint identity mismatch."
            )
        if report["evaluated_targets"] != target_count:
            raise ValueError(
                "Italian test evaluated-target count mismatch."
            )

        temporary_path = report_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(report_path)

    return report


def validate_scientific_benchmarks(
    english_report: dict,
    italian_report: dict,
    protocol: dict,
) -> None:
    """Check that the complete zero-shot benchmark suite was evaluated."""

    expected_tasks = protocol["benchmark_tasks"]

    for language, report in (
        ("en", english_report),
        ("it", italian_report),
    ):
        if report.get("zero_shot") is not True:
            raise ValueError(
                f"Scientific {language.upper()} benchmarks must be zero-shot."
            )

        if report.get("limit", "missing") is not None:
            raise ValueError(
                f"Scientific {language.upper()} benchmarks must be unlimited."
            )

        results = report.get("results")
        if not isinstance(results, dict):
            raise ValueError(
                f"Missing {language.upper()} benchmark results."
            )

        for task in expected_tasks[language]:
            task_name = task["task"]
            metrics = results.get(task_name)

            if not isinstance(metrics, dict):
                raise ValueError(
                    f"Missing {language.upper()} benchmark: {task_name}."
                )

            for metric_name in task["scoring"]:
                value = metrics.get(
                    metric_name,
                    metrics.get(f"{metric_name},none"),
                )

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError(
                        f"Invalid {language.upper()} "
                        f"{task_name}/{metric_name}: {value}."
                    )

def validate_scientific_loss_metadata(loss_report: dict) -> None:
    """Require resolved execution metadata from both CE scorers."""

    required_fields = (
        "validation_sha256",
        "device",
        "dtype",
        "attention_backend",
        "loss_backend",
    )

    for language in ("en", "it"):
        report = loss_report[language]

        for field in required_fields:
            value = report.get(field)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Missing scientific {language.upper()} "
                    f"loss metadata: {field}."
                )

        if report["device"] == "auto" or report["dtype"] == "auto":
            raise ValueError(
                f"Unresolved scientific {language.upper()} "
                "device or dtype."
            )

def validate_scientific_coverage(loss_report: dict, protocol: dict) -> None:
    expected = {
        "en": (
            "validation_tokens",
            protocol["english_frozen_targets"],
        ),
        "it": (
            "evaluated_targets",
            protocol["it_dev_full_targets"],
        ),
    }

    for language, (field, required_targets) in expected.items():
        report = loss_report[language]
        actual_targets = report.get(field)

        if (
            type(actual_targets) is not int
            or actual_targets != required_targets
        ):
            raise ValueError(
                f"Incomplete scientific {language.upper()} coverage: "
                f"expected {required_targets} targets, "
                f"got {actual_targets}."
            )

    if loss_report["it"].get("split", "dev") != "dev":
        raise ValueError(
            "Scientific checkpoint evaluation must use Italian dev."
        )


def evaluate_model(
    checkpoint: Path,
    data_dir: Path,
    italian_data_dir: Path,
    output_dir: Path,
    experiment_id: str,
    batch_size: int = 1,
    limit: int | None = None,
    loss_batch_size: int = 4,
    loss_device: str = "auto",
    loss_dtype: str = "auto",
    italian_target_count: int | None = None,
    scientific: bool = False,
) -> dict:
    checkpoint = Path(checkpoint).resolve()
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    italian_data_dir = Path(italian_data_dir).expanduser().resolve()
    if type(scientific) is not bool:
        raise ValueError("scientific must be boolean.")
    protocol_id = None

    if scientific:
        protocol = load_protocol()
        protocol_id = protocol["protocol_id"]

        if limit is not None:
            raise ValueError(
                "Scientific benchmark evaluation requires limit=None."
            )

        if batch_size not in (1, protocol["benchmark_batch_size"]):
            raise ValueError(
                "Scientific benchmark batch size must be 8."
            )

        batch_size = protocol["benchmark_batch_size"]

        if loss_batch_size != protocol["ce_batch_size"]:
            raise ValueError(
                "Scientific CE batch size must be 4."
            )

        required_targets = protocol["it_dev_full_targets"]

        if italian_target_count not in (None, required_targets):
            raise ValueError(
                "Scientific Italian dev evaluation requires "
                f"{required_targets} targets."
            )

        italian_target_count = required_targets

    if batch_size < 1:
        raise ValueError("batch_size deve essere positivo")

    if limit is not None and limit < 1:
        raise ValueError("limit deve essere positivo oppure None")

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    tokenizer_hash = verify_tokenizer_reference(
        data_dir / "tokenizer.json"
    )

    if loss_batch_size < 1:
        raise ValueError("loss_batch_size must be positive.")

    if loss_dtype not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError("Unsupported loss dtype.")

    _, english_validation_hash = validation_files(data_dir)
    _, italian_validation_hash = italian_validation_files(italian_data_dir)

    output_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "experiment_id": experiment_id,
        "run_id": output_dir.name,
        "evaluation_kind": (
            "scientific_full"
            if scientific
            else "smoke" if limit is not None else "exploratory"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "tokenizer": str(data_dir / "tokenizer.json"),
        "tokenizer_sha256": tokenizer_hash,
        "batch_size": batch_size,
        "limit": limit,
        "timing_scope": "Evaluation after input validation and hashing",
        "command": [sys.executable, *sys.orig_argv[1:]],
        "working_directory": str(Path.cwd()),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "packages": {
                package: version(package)
                for package in (
                    "torch",
                    "numpy",
                    "datasets",
                    "tokenizers",
                    "transformers",
                    "lm_eval",
                )
            },
        },
        "loss_evaluation": {
            "english_data_dir": str(data_dir),
            "italian_data_dir": str(italian_data_dir),
            "english_validation_sha256": english_validation_hash,
            "italian_validation_sha256": italian_validation_hash,
            "batch_size": loss_batch_size,
            "device": loss_device,
            "dtype": loss_dtype,
            "sequences": SEQUENCES,
            "sequence_length": SEQ_LEN,
            "italian_requested_targets": italian_target_count,
        },
        "limit_applies_to": "benchmarks",
    }

    with track_run(output_dir, metadata):

        english_path = output_dir / "english.json"

        command = [
            sys.executable,
            "-m", "scripts.evaluate",
            "--checkpoint", str(checkpoint),
            "--data-dir", str(data_dir),
            "--out", str(english_path),
            "--batch-size", str(batch_size),
        ]

        if limit is not None:
            command.extend(["--limit", str(limit)])

        print("Valutazione inglese in corso...")

        with (output_dir / "english.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        english_report = json.loads(
            english_path.read_text(encoding="utf-8")
        )

        loss_report = evaluate_losses(
            checkpoint=checkpoint,
            english_data_dir=data_dir,
            italian_data_dir=italian_data_dir,
            output_dir=output_dir,
            batch_size=loss_batch_size,
            device_spec=loss_device,
            dtype_spec=loss_dtype,
            italian_target_count=italian_target_count,
        )

        if scientific:
            validate_scientific_coverage(loss_report, protocol)
            validate_scientific_loss_metadata(loss_report)

        print("Italian evaluation in progress...", flush=True)

        with (output_dir / "italian.log").open(
            "w", encoding="utf-8"
        ) as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    italian_report = evaluate_italian(
                        checkpoint=checkpoint,
                        data_dir=data_dir,
                        batch_size=batch_size,
                        limit=limit,
                    )
                except BaseException:
                    traceback.print_exc()
                    raise
        if scientific:
            validate_scientific_benchmarks(
                english_report,
                italian_report,
                protocol,
            )

        loss_execution = {}
        for language in ("en", "it"):
            scorer = loss_report[language]

            loss_execution[language] = {
                "data_sha256": scorer.get("validation_sha256"),
                "evaluated_targets": (
                    scorer.get("validation_tokens")
                    if language == "en"
                    else scorer.get("evaluated_targets")
                ),
                "device": scorer.get("device"),
                "dtype": scorer.get("dtype"),
                "attention_backend": scorer.get("attention_backend"),
                "loss_backend": scorer.get("loss_backend"),
            }
        loss_execution["en"]["split"] = "frozen"
        loss_execution["it"]["split"] = "dev"

        report = {
            "experiment_id": experiment_id,
            "run_id": metadata["run_id"],
            "checkpoint": metadata["checkpoint"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "tokenizer_sha256": metadata["tokenizer_sha256"],
            "evaluation_kind": (
                "scientific_full"
                if scientific
                else "smoke" if limit is not None else "exploratory"
            ),
            "en": english_report,
            "it": italian_report,
            "loss": loss_report,
            "loss_execution": loss_execution,
            "protocol_id": protocol_id,
        }

        (output_dir / "evaluation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

        summary = "\n\n".join([
            f"Experiment: {experiment_id}",
            f"Evaluation: {report['evaluation_kind']}",
            "English",
            format_results(english_report),
            "Italian",
            format_results(italian_report),
            (
                "Validation loss\n"
                f"EN targets: {loss_report['en']['validation_tokens']}\n"
                f"IT targets: {loss_report['it']['evaluated_targets']}\n"
                f"EN: CE={loss_report['en']['loss']:.6f}, "
                f"PPL={loss_report['en']['perplexity']:.6f}\n"
                f"IT: CE={loss_report['it']['loss']:.6f}, "
                f"PPL={loss_report['it']['perplexity']:.6f}"
            ),
        ])

        (output_dir / "summary.txt").write_text(
            summary + "\n",
            encoding="utf-8",
        )

        print(summary)

    return report
