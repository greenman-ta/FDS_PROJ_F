import argparse
import csv
import json
from pathlib import Path
from experiments.evaluate.protocol import load_protocol

FIELDS = [
    "run_id",
    "experiment_id",
    "status",
    "evaluation_kind",
    "en_coverage",
    "it_coverage",
    "en_targets",
    "it_targets",
    "checkpoint",
    "reason",
    "run_json",
    "evaluation_json",
]

def classify_loss_coverage(evaluation, protocol):
    result = {
        "en_coverage": "unknown",
        "it_coverage": "unknown",
        "en_targets": "",
        "it_targets": "",
    }
    execution = evaluation.get("loss_execution", {})
    expected = {
        "en": {
            "frozen": protocol["english_frozen_targets"],
        },
        "it": {
            "dev": protocol["it_dev_full_targets"],
            "test": protocol["it_test_targets"],
        },
    }

    for language in ("en", "it"):
        entry = execution.get(language)

        if not isinstance(entry, dict):
            continue

        split = entry.get("split")
        targets = entry.get("evaluated_targets")

        if type(targets) is not int or targets <= 0:
            continue

        result[f"{language}_targets"] = targets

        full_targets = expected[language].get(split)

        if full_targets is None:
            continue

        if targets > full_targets:
            raise ValueError(
                f"{language.upper()} evaluated targets exceed "
                f"full {split} coverage."
            )

        result[f"{language}_coverage"] = (
            "full" if targets == full_targets else "partial"
        )

    return result


def collect_status(run_dirs, output_csv):
    rows = []
    protocol = load_protocol()
    for run_dir in run_dirs:
        run_dir = Path(run_dir)

        run_path = run_dir / "run.json"
        evaluation_path = run_dir / "evaluation.json"

        if not run_path.is_file():
            raise FileNotFoundError(run_path)

        with run_path.open(encoding="utf-8") as file:
            run = json.load(file)

        status = run.get("status")
        if status not in {
            "running", "completed", "failed", "interrupted"
        }:
            raise ValueError(f"Invalid run status: {status}")

        evaluation = None
        if evaluation_path.is_file():
            with evaluation_path.open(encoding="utf-8") as file:
                evaluation = json.load(file)

        reason = run.get("error", "") or ""
        effective_status = status

        if status == "completed" and evaluation is None:
            effective_status = "incomplete"
            reason = "Completed run without evaluation.json"

        if (
            status == "completed"
            and evaluation is not None
            and evaluation.get("evaluation_kind")
            != run.get("evaluation_kind")
        ):
            effective_status = "incomplete"
            reason = "Evaluation kind mismatch"

        coverage = (
            classify_loss_coverage(evaluation, protocol)
            if evaluation is not None
            else {
                "en_coverage": "unknown",
                "it_coverage": "unknown",
                "en_targets": "",
                "it_targets": "",
            }
        )
        if (
            effective_status == "completed"
            and run.get("evaluation_kind") == "scientific_full"
            and (
                coverage["en_coverage"] != "full"
                or coverage["it_coverage"] != "full"
            )
        ):
            effective_status = "incomplete"
            reason = "Scientific evaluation has missing or partial CE coverage"
        rows.append({
            "run_id": run.get("run_id", run_dir.name),
            "experiment_id": run.get("experiment_id", ""),
            "status": effective_status,
            "evaluation_kind": run.get("evaluation_kind", ""),
            "checkpoint": run.get("checkpoint", ""),
            "reason": reason,
            "run_json": str(run_path),
            "evaluation_json": (
                str(evaluation_path)
                if evaluation is not None else ""
            ),
            **coverage,
        })

    if not rows:
        raise ValueError("No evaluation runs provided.")

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Collect evaluation run statuses"
    )

    parser.add_argument(
        "--runs", nargs="+", required=True, type=Path
    )
    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()

    rows = collect_status(args.runs, args.output)
    print(f"Collected {len(rows)} evaluation statuses.")


if __name__ == "__main__":
    main()
