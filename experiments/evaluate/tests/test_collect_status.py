import csv
import json
import pytest
from experiments.evaluate.analysis.collect_status import collect_status

def make_run(tmp_path, status="completed", with_evaluation=True):
    run_dir = tmp_path / "synthetic_run"
    run_dir.mkdir()

    run = {
        "run_id": "synthetic_run",
        "experiment_id": "baseline",
        "status": status,
        "evaluation_kind": "scientific_full",
        "checkpoint": "baseline.pt",
    }

    (run_dir / "run.json").write_text(
        json.dumps(run), encoding="utf-8"
    )


    if with_evaluation:
        evaluation = {
            "experiment_id": "baseline",
            "evaluation_kind": "scientific_full",
            "loss_execution": {
                "en": {
                    "split": "frozen",
                    "evaluated_targets": 262144,
                },
                "it": {
                    "split": "dev",
                    "evaluated_targets": 2000000,
                },
            },
        }

        (run_dir / "evaluation.json").write_text(
            json.dumps(evaluation),
            encoding="utf-8",
        )
    return run_dir


def test_collects_completed_run(tmp_path):
    run_dir = make_run(tmp_path)

    rows = collect_status(
        [run_dir],
        tmp_path / "status.csv",
    )

    assert len(rows) == 1
    assert rows[0]["status"] == "completed"

    with (tmp_path / "status.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        csv_rows = list(csv.DictReader(file))

    assert csv_rows[0]["run_id"] == "synthetic_run"


@pytest.mark.parametrize(
    "status",
    ["failed", "interrupted", "running"],
)
def test_preserves_noncompleted_status(tmp_path, status):
    run_dir = make_run(
        tmp_path,
        status=status,
        with_evaluation=False,
    )

    rows = collect_status(
        [run_dir],
        tmp_path / "status.csv",
    )

    assert rows[0]["status"] == status


def test_detects_missing_evaluation(tmp_path):
    run_dir = make_run(
        tmp_path,
        with_evaluation=False,
    )

    rows = collect_status(
        [run_dir],
        tmp_path / "status.csv",
    )

    assert rows[0]["status"] == "incomplete"
    assert "without evaluation.json" in rows[0]["reason"]


def test_detects_evaluation_kind_mismatch(tmp_path):
    run_dir = make_run(tmp_path)

    evaluation_path = run_dir / "evaluation.json"
    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    evaluation["evaluation_kind"] = "smoke"
    evaluation_path.write_text(
        json.dumps(evaluation), encoding="utf-8"
    )

    rows = collect_status(
        [run_dir],
        tmp_path / "status.csv",
    )

    assert rows[0]["status"] == "incomplete"
    assert "kind mismatch" in rows[0]["reason"]


def test_rejects_missing_run_json(tmp_path):
    run_dir = tmp_path / "missing_run"
    run_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        collect_status(
            [run_dir],
            tmp_path / "status.csv",
        )


def test_rejects_invalid_status(tmp_path):
    run_dir = make_run(tmp_path)

    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["status"] = "unknown"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid run status"):
        collect_status(
            [run_dir],
            tmp_path / "status.csv",
        )


def test_reports_full_loss_coverage(tmp_path):
    run_dir = make_run(tmp_path)

    rows = collect_status([run_dir], tmp_path / "status.csv")
    row = rows[0]

    assert row["status"] == "completed"
    assert row["en_coverage"] == "full"
    assert row["it_coverage"] == "full"
    assert row["en_targets"] == 262144
    assert row["it_targets"] == 2000000


def test_detects_partial_scientific_coverage(tmp_path):
    run_dir = make_run(tmp_path)
    evaluation_path = run_dir / "evaluation.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    evaluation["loss_execution"]["it"]["evaluated_targets"] = 262144

    evaluation_path.write_text(
        json.dumps(evaluation), encoding="utf-8"
    )

    rows = collect_status([run_dir], tmp_path / "status.csv")
    row = rows[0]

    assert row["en_coverage"] == "full"
    assert row["it_coverage"] == "partial"
    assert row["it_targets"] == 262144
    assert row["status"] == "incomplete"
    assert "partial CE coverage" in row["reason"]


def test_reports_unknown_loss_coverage(tmp_path):
    run_dir = make_run(tmp_path)
    evaluation_path = run_dir / "evaluation.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )
    evaluation.pop("loss_execution")

    evaluation_path.write_text(
        json.dumps(evaluation), encoding="utf-8"
    )

    rows = collect_status([run_dir], tmp_path / "status.csv")
    row = rows[0]

    assert row["en_coverage"] == "unknown"
    assert row["it_coverage"] == "unknown"
    assert row["status"] == "incomplete"


def test_rejects_excessive_loss_coverage(tmp_path):
    run_dir = make_run(tmp_path)
    evaluation_path = run_dir / "evaluation.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    evaluation["loss_execution"]["it"]["evaluated_targets"] = 2000001

    evaluation_path.write_text(
        json.dumps(evaluation), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="exceed"):
        collect_status([run_dir], tmp_path / "status.csv")


def test_classifies_italian_test_coverage(tmp_path):
    run_dir = make_run(tmp_path)
    evaluation_path = run_dir / "evaluation.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    evaluation["loss_execution"]["it"] = {
        "split": "test",
        "evaluated_targets": 5000000,
    }
    evaluation["evaluation_kind"] = "exploratory"

    evaluation_path.write_text(
        json.dumps(evaluation), encoding="utf-8"
    )

    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["evaluation_kind"] = "exploratory"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    rows = collect_status([run_dir], tmp_path / "status.csv")

    assert rows[0]["it_coverage"] == "full"
    assert rows[0]["it_targets"] == 5000000
    assert rows[0]["status"] == "completed"
