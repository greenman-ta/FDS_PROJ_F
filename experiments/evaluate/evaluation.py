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
        # Replace the previous state only after writing the complete JSON.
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
) -> dict:
    """Evaluate English and Italian loss with matching execution settings."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    # Validate both holdouts before loading either model.
    validation_files(english_data_dir)
    italian_validation_files(italian_data_dir)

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

    with (output_dir / "italian_loss.log").open(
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
                )
            except BaseException:
                traceback.print_exc()
                raise

    (output_dir / "italian_loss.json").write_text(
        json.dumps(italian_report, indent=2) + "\n",
        encoding="utf-8",
    )

    return {"en": english_report, "it": italian_report}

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
) -> dict:
    checkpoint = Path(checkpoint).resolve()
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    italian_data_dir = Path(italian_data_dir).expanduser().resolve()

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
        "evaluation_kind": "smoke" if limit is not None else "full",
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
        )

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

        report = {
            "experiment_id": experiment_id,
            "evaluation_kind": "smoke" if limit is not None else "full",
            "en": english_report,
            "it": italian_report,
            "loss": loss_report,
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
                f"Validation loss — {SEQUENCES} × {SEQ_LEN} targets per language\n"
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