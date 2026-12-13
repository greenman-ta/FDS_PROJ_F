import argparse
import csv
import json
import math
from pathlib import Path
from experiments.evaluate.protocol import load_protocol
from experiments.evaluate.analysis.checkpoint_metadata import POSITION_FIELDS, checkpoint_position

def extract_n_examples(language_report, task_name):
    raw_results = language_report.get("raw_results", {})

    if not isinstance(raw_results, dict):
        return None

    samples = raw_results.get("n-samples", {})

    if not isinstance(samples, dict):
        return None

    entry = samples.get(task_name)

    if isinstance(entry, int) and not isinstance(entry, bool):
        return entry if entry >= 0 else None

    if isinstance(entry, dict):
        value = entry.get("effective")

        if type(value) is int and value >= 0:
            return value

    return None


def collect_benchmarks(evaluations, output_csv, *, training_dirs=None, baseline_evaluation=None):
    baseline_hash = None
    if baseline_evaluation is not None:
        baseline_hash = json.loads(Path(baseline_evaluation).read_text(encoding="utf-8"))["checkpoint_sha256"]
    if training_dirs is not None and baseline_hash is None:
        raise ValueError("Registry collection requires an explicit baseline evaluation")
    rows = []
    protocol = load_protocol()
    for evaluation_path in evaluations:
        evaluation_path = Path(evaluation_path)

        with evaluation_path.open(encoding="utf-8") as file:
            report = json.load(file)

        position = (checkpoint_position(report, training_dirs, baseline_hash=baseline_hash)
                    if training_dirs is not None else {"position_source": "unresolved"})
        experiment_id = report["experiment_id"]
        evaluation_kind = report["evaluation_kind"]

        loss_execution = report.get("loss_execution", {})
        run_id = report.get("run_id", "")
        protocol_id = report.get("protocol_id", "")
        checkpoint_sha256 = report.get("checkpoint_sha256", "")

        if evaluation_kind == "scientific_full":
            required_metadata = {
                "run_id": run_id,
                "protocol_id": protocol_id,
                "checkpoint_sha256": checkpoint_sha256,
            }

            for field, value in required_metadata.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Scientific evaluation missing {field}."
                    )

            if protocol_id != protocol["protocol_id"]:
                raise ValueError(
                    "Scientific evaluation protocol_id mismatch."
                )

            if (
                len(checkpoint_sha256) != 64
                or any(
                    char not in "0123456789abcdefABCDEF"
                    for char in checkpoint_sha256
                )
            ):
                raise ValueError(
                    "Invalid scientific checkpoint_sha256."
                )

        for language in ("en", "it"):
            language_report = report[language]
            results = language_report.get("results", {})

            if evaluation_kind == "scientific_full":
                expected_tasks = {
                    item["task"]
                    for item in protocol["benchmark_tasks"][language]
                }
                missing_tasks = expected_tasks - set(results)
                if missing_tasks:
                    raise ValueError(
                        f"Incomplete scientific {language.upper()} "
                        f"benchmarks: missing {sorted(missing_tasks)}"
                    )

                scoring = {item["task"]: item["scoring"] for item in protocol["benchmark_tasks"][language]}
                for task_name in expected_tasks:
                    task_metrics = results[task_name]

                    if not isinstance(task_metrics, dict):
                        raise ValueError(
                            f"Invalid scientific benchmark: {task_name}"
                        )

                    for metric_name in scoring[task_name]:
                        if (
                            metric_name not in task_metrics
                            and f"{metric_name},none" not in task_metrics
                        ):
                            raise ValueError(
                                f"Missing scientific metric: "
                                f"{task_name}/{metric_name}"
                            )

            split_by_task = {
                item["task"]: item["split"]
                for item in protocol["benchmark_tasks"][language]
            }

            for task, metrics in results.items():
                task_split = split_by_task.get(task, "unknown")
                task_metrics = next((item["scoring"] for item in protocol["benchmark_tasks"][language] if item["task"] == task), ["acc", "acc_norm"])
                for metric in task_metrics:
                    value = metrics.get(
                        f"{metric},none",
                        metrics.get(metric),
                    )

                    if value is None:
                        if evaluation_kind == "scientific_full":
                            raise ValueError(
                                f"Missing scientific metric value: "
                                f"{language}/{task}/{metric}"
                            )
                        continue

                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or not 0 <= value <= 1
                    ):
                        raise ValueError(
                            f"Invalid {language}/{task}/{metric}"
                        )

                    stderr = metrics.get(
                        f"{metric}_stderr,none",
                        metrics.get(f"{metric}_stderr"),
                    )

                    if stderr is not None and (
                        isinstance(stderr, bool)
                        or not isinstance(stderr, (int, float))
                        or not math.isfinite(stderr)
                        or stderr < 0
                    ):
                        raise ValueError(
                            f"Invalid stderr for {language}/{task}/{metric}"
                        )

                    rows.append({
                        **position,
                        "experiment_id": experiment_id,
                        "evaluation_kind": evaluation_kind,
                        "language": language,
                        "task": task,
                        "metric": metric,
                        "value": value,
                        "stderr": stderr,
                        "checkpoint": report.get("checkpoint", ""),
                        "source_json": str(evaluation_path),
                        "run_id": run_id,
                        "protocol_id": protocol_id,
                        "checkpoint_sha256": checkpoint_sha256,
                        "split": task_split,
                        "n_examples": extract_n_examples(
                            language_report, task
                        ),
                    })

    if not rows:
        raise ValueError("No benchmark metrics found")

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = POSITION_FIELDS + [
        "experiment_id",
        "run_id",
        "protocol_id",
        "checkpoint",
        "checkpoint_sha256",
        "evaluation_kind",
        "language",
        "split",
        "task",
        "metric",
        "value",
        "stderr",
        "n_examples",
        "source_json",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Collect benchmark metrics from saved evaluations"
    )
    parser.add_argument(
        "--evaluations",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument("--training-dirs", type=Path, nargs="+")
    parser.add_argument("--baseline-evaluation", type=Path)
    args = parser.parse_args()
    if (args.training_dirs is None) != (args.baseline_evaluation is None):
        parser.error("Use --training-dirs and --baseline-evaluation together")

    rows = collect_benchmarks(args.evaluations, args.output,
                              training_dirs=args.training_dirs,
                              baseline_evaluation=args.baseline_evaluation)
    print(f"Collected {len(rows)} benchmark metrics")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
