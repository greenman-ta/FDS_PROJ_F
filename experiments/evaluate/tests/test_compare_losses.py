import csv
import json
import pytest
from experiments.evaluate.analysis.compare_losses import compare_losses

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
        json.dumps(summary), encoding="utf-8"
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
    """Reject comparisons when validation datasets differ."""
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
        json.dumps(summary), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Incompatible"):
        compare_losses(summary_path, output_csv)

    assert not output_csv.exists()
