import csv
import json
import pytest
from experiments.evaluate.analysis.compare_losses import compare_losses
import copy

def add_coverage_metadata(summary):
    """Populate valid coverage metadata in synthetic test reports."""

    for result in summary.values():
        for language, split, full_targets in (
            ("en", "frozen", 262_144),
            ("it", "dev", 2_000_000),
        ):
            report = result[language]
            actual = report["evaluated_targets"]

            report["split"] = split
            report["expected_full_targets"] = full_targets
            report["coverage"] = (
                "full" if actual == full_targets else "partial"
            )

    return summary

def test_compare_losses(tmp_path):

    summary = {
        "baseline": {
            "protocol_id": "track-f-evaluation-v1",
            "it": {
                "loss": 5.2,
                "perplexity": 181.27,
                "data_sha256": "it-test-hash",
                "evaluated_targets": 2051,
            },
            "en": {
                "loss": 3.1,
                "perplexity": 22.20,
                "data_sha256": "en-frozen-hash",
                "evaluated_targets": 262144,
            },
        },
        "run_a_best": {
            "protocol_id": "track-f-evaluation-v1",
            "it": {
                "loss": 4.4,
                "perplexity": 81.45,
                "data_sha256": "it-test-hash",
                "evaluated_targets": 2051,
            },
            "en": {
                "loss": 3.65,
                "perplexity": 38.47,
                "data_sha256": "en-frozen-hash",
                "evaluated_targets": 262144,
            },
        },
        "run_b_best": {
            "protocol_id": "track-f-evaluation-v1",
            "it": {
                "loss": 4.6,
                "perplexity": 99.48,
                "data_sha256": "it-test-hash",
                "evaluated_targets": 2051,
            },
            "en": {
                "loss": 3.25,
                "perplexity": 25.79,
                "data_sha256": "en-frozen-hash",
                "evaluated_targets": 262144,
            },
        },
    }

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "reports" / "loss_comparison.csv"

    summary_path.write_text(
        json.dumps(add_coverage_metadata(summary)),
        encoding="utf-8",
    )
    rows = compare_losses(summary_path, output_csv)

    assert len(rows) == 3
    assert output_csv.is_file()

    by_name = {row["checkpoint"]: row for row in rows}

    assert by_name["baseline"]["delta_it_ce"] == pytest.approx(0.0)
    assert by_name["baseline"]["delta_en_ce"] == pytest.approx(0.0)

    assert by_name["run_a_best"]["delta_it_ce"] == pytest.approx(-0.8)
    assert by_name["run_a_best"]["delta_en_ce"] == pytest.approx(0.55)

    assert by_name["run_b_best"]["delta_it_ce"] == pytest.approx(-0.6)
    assert by_name["run_b_best"]["delta_en_ce"] == pytest.approx(0.15)

    with output_csv.open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))

    assert len(csv_rows) == 3
    assert csv_rows[0]["checkpoint"] == "baseline"


def test_rejects_missing_baseline(tmp_path):
    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps({
            "run_a_best": {
                "it": {"loss": 4.4, "perplexity": 81.45},
                "en": {"loss": 3.65, "perplexity": 38.47},
            }
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing baseline"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()


def test_rejects_incompatible_datasets(tmp_path):
    summary = {
        "baseline": {
            "protocol_id": "track-f-evaluation-v1",
            "it": {
                "loss": 5.2,
                "perplexity": 181.27,
                "data_sha256": "italian-original",
                "evaluated_targets": 2051,
            },
            "en": {
                "loss": 3.1,
                "perplexity": 22.20,
                "data_sha256": "english-frozen",
                "evaluated_targets": 262144,
            },
        },
        "run_b_best": {
            "protocol_id": "track-f-evaluation-v1",
            "it": {
                "loss": 4.6,
                "perplexity": 99.48,
                "data_sha256": "italian-different",
                "evaluated_targets": 2051,
            },
            "en": {
                "loss": 3.25,
                "perplexity": 25.79,
                "data_sha256": "english-frozen",
                "evaluated_targets": 262144,
            },
        },
    }

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps(add_coverage_metadata(summary)),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Incompatible"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("split", "test"),
        ("coverage", "partial"),
    ],
)
def test_rejects_incompatible_split_or_coverage(
    tmp_path, field, new_value
):
    baseline = {
        "protocol_id": "track-f-evaluation-v1",
        "en": {
            "loss": 3.0,
            "perplexity": 20.085,
            "data_sha256": "english-hash",
            "evaluated_targets": 262144,
            "expected_full_targets": 262144,
            "split": "frozen",
            "coverage": "full",
        },
        "it": {
            "loss": 4.0,
            "perplexity": 54.598,
            "data_sha256": "italian-hash",
            "evaluated_targets": 2000000,
            "expected_full_targets": 2000000,
            "split": "dev",
            "coverage": "full",
        },
    }

    run_a = copy.deepcopy(baseline)
    run_a["it"]["loss"] = 3.5
    run_a["it"][field] = new_value

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps({
            "baseline": baseline,
            "run_a": run_a,
        }),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Incompatible|Inconsistent",
    ):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()


def test_rejects_nonfinite_perplexity(tmp_path):
    report = {
        "protocol_id": "track-f-evaluation-v1",
        "en": {
            "loss": 3.0,
            "perplexity": float("inf"),
            "data_sha256": "english-hash",
            "evaluated_targets": 262144,
        },
        "it": {
            "loss": 4.0,
            "perplexity": 54.598,
            "data_sha256": "italian-hash",
            "evaluated_targets": 2000000,
        },
    }

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps(
            add_coverage_metadata({"baseline": report})
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Non-finite"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()


@pytest.mark.parametrize(
    "actual,expected,declared",
    [
        (2051, 2000000, "full"),
        (2000000, 2000000, "partial"),
    ],
)
def test_rejects_inconsistent_coverage(
    tmp_path, actual, expected, declared
):
    report = {
        "protocol_id": "track-f-evaluation-v1",
        "en": {
            "loss": 3.0,
            "perplexity": 20.085,
            "data_sha256": "en-hash",
            "evaluated_targets": 262144,
            "expected_full_targets": 262144,
            "split": "frozen",
            "coverage": "full",
        },
        "it": {
            "loss": 4.0,
            "perplexity": 54.598,
            "data_sha256": "it-hash",
            "evaluated_targets": actual,
            "expected_full_targets": expected,
            "split": "dev",
            "coverage": declared,
        },
    }

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps({"baseline": report}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Inconsistent"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()


def test_rejects_missing_coverage_metadata(tmp_path):
    report = {
        "protocol_id": "track-f-evaluation-v1",
        "en": {
            "loss": 3.0,
            "perplexity": 20.085,
            "data_sha256": "english-hash",
            "evaluated_targets": 262144,
            "expected_full_targets": 262144,
            "split": "frozen",
            "coverage": "full",
        },
        "it": {
            "loss": 4.0,
            "perplexity": 54.598,
            "data_sha256": "italian-hash",
            "evaluated_targets": 2000000,
            # Missing split, coverage and expected_full_targets.
        },
    }

    summary_path = tmp_path / "summary.json"
    output_csv = tmp_path / "comparison.csv"

    summary_path.write_text(
        json.dumps({"baseline": report}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="coverage metadata"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()
