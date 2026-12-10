import csv
import pytest
from experiments.evaluate.analysis.plot_benchmarks import (
    plot_benchmarks,
)

def write_benchmark_csv(path, rows):
    fields = [
        "experiment_id",
        "evaluation_kind",
        "language",
        "task",
        "metric",
        "value",
        "stderr",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_generates_benchmark_plots(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    output_dir = tmp_path / "plots"

    rows = []

    for experiment_id, accuracy in [
        ("baseline", 0.40),
        ("run_a", 0.46),
        ("run_b", 0.44),
    ]:
        for language, task in [
            ("en", "hellaswag"),
            ("it", "hellaswag_ita"),
        ]:
            for metric in ("acc", "acc_norm"):
                rows.append({
                    "experiment_id": experiment_id,
                    "evaluation_kind": "scientific_full",
                    "language": language,
                    "task": task,
                    "metric": metric,
                    "value": accuracy,
                    "stderr": 0.01,
                })

    write_benchmark_csv(csv_path, rows)

    outputs = plot_benchmarks(csv_path, output_dir)

    assert len(outputs) == 4
    assert all(path.is_file() for path in outputs.values())


@pytest.mark.parametrize(
    "invalid_value",
    ["nan", "inf", "-0.2", "1.5"],
)
def test_rejects_invalid_benchmark_values(tmp_path, invalid_value):
    csv_path = tmp_path / "benchmarks.csv"

    write_benchmark_csv(csv_path, [{
        "experiment_id": "baseline",
        "evaluation_kind": "scientific_full",
        "language": "en",
        "task": "hellaswag",
        "metric": "acc",
        "value": invalid_value,
        "stderr": 0.01,
    }])

    with pytest.raises(ValueError, match="Invalid"):
        plot_benchmarks(csv_path, tmp_path / "plots")


def test_rejects_empty_benchmark_csv(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    write_benchmark_csv(csv_path, [])

    with pytest.raises(ValueError, match="No benchmark results"):
        plot_benchmarks(csv_path, tmp_path / "plots")


def test_separates_scientific_and_smoke_plots(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    output_dir = tmp_path / "plots"

    write_benchmark_csv(csv_path, [
        {
            "experiment_id": "baseline",
            "evaluation_kind": "scientific_full",
            "language": "en",
            "task": "hellaswag",
            "metric": "acc",
            "value": 0.42,
            "stderr": 0.01,
        },
        {
            "experiment_id": "smoke_run",
            "evaluation_kind": "smoke",
            "language": "en",
            "task": "hellaswag",
            "metric": "acc",
            "value": 0.45,
            "stderr": 0.02,
        },
    ])

    outputs = plot_benchmarks(csv_path, output_dir)

    assert len(outputs) == 2

    assert (
        output_dir / "scientific_full" / "en_hellaswag_acc.png"
    ).is_file()

    assert (
        output_dir / "smoke" / "en_hellaswag_acc.png"
    ).is_file()


@pytest.mark.parametrize(
    "invalid_stderr",
    ["nan", "inf", "-0.01", "invalid"],
)
def test_rejects_invalid_stderr(tmp_path, invalid_stderr):
    csv_path = tmp_path / "benchmarks.csv"
    write_benchmark_csv(csv_path, [{
        "experiment_id": "baseline",
        "evaluation_kind": "scientific_full",
        "language": "en",
        "task": "hellaswag",
        "metric": "acc",
        "value": 0.42,
        "stderr": invalid_stderr,
    }])

    with pytest.raises(ValueError, match="Invalid benchmark stderr"):
        plot_benchmarks(csv_path, tmp_path / "plots")


def test_accepts_missing_stderr(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    write_benchmark_csv(csv_path, [{
        "experiment_id": "baseline",
        "evaluation_kind": "exploratory",
        "language": "en",
        "task": "hellaswag",
        "metric": "acc",
        "value": 0.42,
        "stderr": "",
    }])

    outputs = plot_benchmarks(csv_path, tmp_path / "plots")

    assert len(outputs) == 1
    assert all(path.is_file() for path in outputs.values())
