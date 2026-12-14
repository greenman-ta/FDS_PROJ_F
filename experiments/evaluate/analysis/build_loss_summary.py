import argparse
import json
from pathlib import Path
from experiments.evaluate.checkpoint_runner import (
    classify_target_coverage,
    normalize_loss_report,
)
from experiments.evaluate.protocol import load_protocol
from experiments.evaluate.analysis.checkpoint_metadata import checkpoint_position

def load_scientific_evaluation(source, protocol):
    source = Path(source)
    run_dir = source if source.is_dir() else source.parent

    evaluation_path = run_dir / "evaluation.json"
    run_path = run_dir / "run.json"

    if not evaluation_path.is_file():
        raise FileNotFoundError(evaluation_path)
    if not run_path.is_file():
        raise FileNotFoundError(run_path)

    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))

    if run.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir}")

    if (
        run.get("evaluation_kind") != "scientific_full"
        or evaluation.get("evaluation_kind") != "scientific_full"
    ):
        raise ValueError(f"Not a scientific_full evaluation: {run_dir}")

    if run.get("run_id") != evaluation.get("run_id"):
        raise ValueError(f"Run identity mismatch: {run_dir}")

    if (
        run.get("checkpoint_sha256")
        != evaluation.get("checkpoint_sha256")
    ):
        raise ValueError(f"Checkpoint identity mismatch: {run_dir}")

    if evaluation.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError(f"Evaluation protocol mismatch: {run_dir}")

    loss_reports = evaluation.get("loss")
    if not isinstance(loss_reports, dict):
        raise ValueError(f"Missing loss reports: {run_dir}")

    expected_targets = {
        "en": protocol["english_frozen_targets"],
        "it": protocol["it_dev_full_targets"],
    }
    normalized = {}
    for language in ("en", "it"):
        if language not in loss_reports:
            raise ValueError(
                f"Missing {language} loss report: {run_dir}"
            )

        report = normalize_loss_report(
            loss_reports[language], language
        )
        report = classify_target_coverage(
            report, expected_targets[language]
        )

        if report["coverage"] != "full":
            raise ValueError(
                f"Partial {language} scientific coverage: {run_dir}"
            )

        normalized[language] = report

    #validate that execution metadata matches the measured loss
    loss_execution = evaluation.get("loss_execution")
    if not isinstance(loss_execution, dict):
        raise ValueError(f"Missing loss execution metadata: {run_dir}")

    execution_fields = (
        "data_sha256",
        "evaluated_targets",
        "split",
        "device",
        "dtype",
        "attention_backend",
        "loss_backend",
    )
    for language in ("en", "it"):
        execution = loss_execution.get(language)
        if not isinstance(execution, dict):
            raise ValueError(
                f"Missing {language} execution metadata: {run_dir}"
            )

        measured = normalized[language]
        for field in execution_fields:
            if (
                execution.get(field) is None
                or measured.get(field) is None
                or execution[field] != measured[field]
            ):
                raise ValueError(
                    f"Inconsistent {language} {field} "
                    f"execution metadata: {run_dir}"
                )
    return {
        **({"cpt_metadata": evaluation["cpt_metadata"]} if "cpt_metadata" in evaluation else {}),
        "experiment_id": evaluation["experiment_id"],
        "run_id": evaluation["run_id"],
        "evaluation_kind": "scientific_full",
        "protocol_id": evaluation["protocol_id"],
        "checkpoint": evaluation["checkpoint"],
        "checkpoint_sha256": evaluation["checkpoint_sha256"],
        "tokenizer_sha256": evaluation["tokenizer_sha256"],
        "loss_execution": evaluation.get("loss_execution", {}),
        "source_evaluation": str(evaluation_path.resolve()),
        "source_run": str(run_path.resolve()),
        "en": normalized["en"],
        "it": normalized["it"],
    }


def build_loss_summary(evaluations, output_path, protocol_path=None, *, training_dirs=None):
    protocol = (
        load_protocol()
        if protocol_path is None
        else load_protocol(protocol_path)
    )
    if "baseline" not in evaluations:
        raise ValueError("Missing baseline evaluation.")
    summary = {
        name: load_scientific_evaluation(source, protocol)
        for name, source in evaluations.items()
    }

    baseline = summary["baseline"]
    for name, result in summary.items():
        if training_dirs is not None:
            result.update(checkpoint_position(result, training_dirs,
                                               baseline_hash=baseline["checkpoint_sha256"]))
        for language in ("en", "it"):
            reference = baseline[language]
            current = result[language]

            for field in (
                "data_sha256",
                "split",
                "evaluated_targets",
                "expected_full_targets",
                "coverage",
            ):
                if current[field] != reference[field]:
                    raise ValueError(
                        f"Incompatible {language} {field} for {name}"
                    )

        if result["tokenizer_sha256"] != baseline["tokenizer_sha256"]:
            raise ValueError(f"Tokenizer mismatch for {name}")

        for language in ("en", "it"):
            for field in (
                "device",
                "dtype",
                "attention_backend",
                "loss_backend",
            ):
                expected = baseline["loss_execution"][language][field]
                actual = result["loss_execution"][language][field]

                if actual != expected:
                    raise ValueError(
                        f"Incompatible {language} {field} for {name}"
                    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )
    temporary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Build loss summary from saved scientific evaluations."
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("summary.json")
    )
    parser.add_argument("--training-dirs", type=Path, nargs="+", required=True,
                        help="Training directories containing checkpoints.json and resolved_config.json")
    args = parser.parse_args()

    build_loss_summary(
        {
            "baseline": args.baseline,
            "run_a": args.run_a,
            "run_b": args.run_b,
        },
        args.output,
        training_dirs=args.training_dirs,
    )


if __name__ == "__main__":
    main()
