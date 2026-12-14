import csv
import json
import pytest
from experiments.evaluate.analysis.collect_benchmarks import (
    collect_benchmarks,
)
from experiments.evaluate.protocol import load_protocol
def make_evaluation():
    return {
        "experiment_id": "synthetic_baseline",
        "evaluation_kind": "exploratory",
        "checkpoint": "synthetic_checkpoint.pt",
        "en": {
            "results": {
                "hellaswag": {
                    "acc,none": 0.42,
                    "acc_stderr,none": 0.01,
                    "acc_norm,none": 0.45,
                    "acc_norm_stderr,none": 0.02,
                },
            },
        },
        "it": {
            "results": {
                "hellaswag_ita": {
                    "acc,none": 0.35,
                    "acc_stderr,none": 0.03,
                    "acc_norm,none": 0.38,
                    "acc_norm_stderr,none": 0.04,
                },
            },
        },
    }


def make_scientific_evaluation():
    """Build a complete synthetic scientific benchmark report."""

    protocol = load_protocol()
    report = make_evaluation()

    report.update({
        "evaluation_kind": "scientific_full",
        "run_id": "synthetic_run_001",
        "protocol_id": protocol["protocol_id"],
        "checkpoint_sha256": "a" * 64,
    })

    for language in ("en", "it"):
        report[language]["results"] = {
            task["task"]: {
                "acc,none": 0.42,
                "acc_norm,none": 0.45,
            }
            for task in protocol["benchmark_tasks"][language]
        }

    return report

def test_collects_benchmark_metrics(tmp_path):
    source = tmp_path / "evaluation.json"
    output = tmp_path / "benchmark_metrics.csv"

    source.write_text(
        json.dumps(make_evaluation()),
        encoding="utf-8",
    )

    rows = collect_benchmarks([source], output)

    assert len(rows) == 4
    assert output.is_file()

    with output.open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))

    assert len(csv_rows) == 4

    by_key = {
        (row["language"], row["metric"]): row
        for row in csv_rows
    }

    assert float(by_key["en", "acc"]["value"]) == 0.42
    assert float(by_key["en", "acc"]["stderr"]) == 0.01
    assert float(by_key["it", "acc_norm"]["value"]) == 0.38
    assert float(by_key["it", "acc_norm"]["stderr"]) == 0.04


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), -0.1, 1.1],
)
def test_rejects_invalid_accuracy(tmp_path, invalid_value):
    report = make_evaluation()
    report["en"]["results"]["hellaswag"]["acc,none"] = invalid_value

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )


def test_rejects_missing_metrics(tmp_path):
    report = make_evaluation()
    report["en"]["results"] = {}
    report["it"]["results"] = {}

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="No benchmark metrics"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )

def test_rejects_incomplete_scientific_evaluation(tmp_path):
    report = make_scientific_evaluation()
    report["it"]["results"].pop(
        next(iter(report["it"]["results"]))
    )

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Incomplete scientific"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )


def test_accepts_complete_scientific_evaluation(tmp_path):
    protocol = load_protocol()
    report = make_scientific_evaluation()

    for language in ("en", "it"):
        report[language]["results"] = {
            task["task"]: {
                "acc,none": 0.42,
                "acc_norm,none": 0.45,
            }
            for task in protocol["benchmark_tasks"][language]
        }

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    rows = collect_benchmarks(
        [source],
        tmp_path / "metrics.csv",
    )

    assert len(rows) == sum(len(task["scoring"]) for tasks in protocol["benchmark_tasks"].values() for task in tasks)
    assert {row["language"] for row in rows} == {"en", "it"}


def test_rejects_null_scientific_metric(tmp_path):
    protocol = load_protocol()
    report = make_scientific_evaluation()
    report["en"]["results"]["hellaswag"]["acc,none"] = None

    for language in ("en", "it"):
        report[language]["results"] = {
            task["task"]: {
                "acc,none": 0.42,
                "acc_norm,none": 0.45,
            }
            for task in protocol["benchmark_tasks"][language]
        }

    report["en"]["results"]["hellaswag"]["acc,none"] = None

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Missing scientific metric value"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )


@pytest.mark.parametrize(
    "missing_field",
    ["run_id", "protocol_id", "checkpoint_sha256"],
)
def test_rejects_missing_scientific_metadata(
    tmp_path, missing_field
):
    report = make_scientific_evaluation()
    report.pop(missing_field)

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=f"Scientific evaluation missing {missing_field}",
    ):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )


def test_rejects_scientific_protocol_mismatch(tmp_path):
    report = make_scientific_evaluation()
    report["protocol_id"] = "different-protocol"

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol_id mismatch"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )


def test_rejects_invalid_scientific_checkpoint_hash(tmp_path):
    report = make_scientific_evaluation()
    report["checkpoint_sha256"] = "invalid-hash"

    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid scientific checkpoint_sha256"):
        collect_benchmarks(
            [source],
            tmp_path / "metrics.csv",
        )
