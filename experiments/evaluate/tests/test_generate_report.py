import json
import pytest
from experiments.evaluate.analysis.generate_report import (
    generate_loss_report,
)

def make_result(it_loss, en_loss, it_hash="italian-dev"):
    return {
        "protocol_id": "track-f-evaluation-v1",
        "it": {
            "loss": it_loss,
            "perplexity": 2.71828 ** it_loss,
            "data_sha256": it_hash,
            "evaluated_targets": 2051,
            "split": "dev",
            "coverage": "partial",
            "expected_full_targets": 2000000,
        },
        "en": {
            "loss": en_loss,
            "perplexity": 2.71828 ** en_loss,
            "data_sha256": "english-frozen",
            "evaluated_targets": 262144,
            "split": "frozen",
            "coverage": "full",
            "expected_full_targets": 262144,
        },
    }


def test_generates_complete_loss_report(tmp_path):
    summary = {
        "baseline": make_result(5.2, 3.1),
        "run_a_best": make_result(4.4, 3.65),
        "run_b_best": make_result(4.6, 3.25),
    }

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(summary), encoding="utf-8"
    )

    output_dir = tmp_path / "report"

    result = generate_loss_report(summary_path, output_dir)

    assert result["checkpoint_count"] == 3
    assert result["csv"].is_file()
    assert len(result["plots"]) == 4

    for plot_path in result["plots"].values():
        assert plot_path.is_file()
        assert plot_path.stat().st_size > 0


def test_rejects_incompatible_report(tmp_path):
    summary = {
        "baseline": make_result(5.2, 3.1),
        "run_a_best": make_result(
            4.4, 3.65, it_hash="different-dev"
        ),
    }

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(summary), encoding="utf-8"
    )

    output_dir = tmp_path / "report"

    with pytest.raises(ValueError, match="Incompatible"):
        generate_loss_report(summary_path, output_dir)

    assert not (output_dir / "loss_comparison.csv").exists()
    assert not (output_dir / "plots").exists()


def test_generate_report_cli(tmp_path):
    """Check that the report can be generated from the CLI."""
    import subprocess
    import sys

    summary = {
        "baseline": make_result(5.2, 3.1),
        "run_a_best": make_result(4.4, 3.65),
        "run_b_best": make_result(4.6, 3.25),
    }

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(summary), encoding="utf-8"
    )

    output_dir = tmp_path / "report"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.evaluate.analysis.generate_report",
            "--summary",
            str(summary_path),
            "--output",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Compared checkpoints: 3" in result.stdout

    assert (output_dir / "loss_comparison.csv").is_file()

    for name in ("it_ce", "en_ce", "it_ppl", "en_ppl"):
        assert (output_dir / "plots" / f"{name}.png").is_file()
