import json
import pytest
from experiments.evaluate.analysis import generate_report
from experiments.evaluate.analysis.generate_report import (
    generate_loss_report,
    format_tokenizer_results,
)
import csv
from experiments.evaluate.analysis.generate_report import (
    format_benchmark_results,
)
from experiments.evaluate.analysis.generate_report import (
    generate_track_f_report,
)
from pathlib import Path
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

def test_format_benchmark_results(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    rows = [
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
            "experiment_id": "run_a",
            "evaluation_kind": "smoke",
            "language": "it",
            "task": "hellaswag_ita",
            "metric": "acc_norm",
            "value": 0.48,
            "stderr": "",
        },
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = format_benchmark_results(csv_path)

    assert "## Benchmark results" in result
    assert "EN — scientific_full" in result
    assert "IT — smoke" in result
    assert "0.4200" in result
    assert "0.4800" in result
    assert "N/A" in result


def test_format_benchmark_results_rejects_invalid_accuracy(tmp_path):
    csv_path = tmp_path / "benchmarks.csv"
    rows = [{
        "experiment_id": "baseline",
        "evaluation_kind": "scientific_full",
        "language": "en",
        "task": "hellaswag",
        "metric": "acc",
        "value": "nan",
        "stderr": 0.01,
    }]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Invalid benchmark accuracy"):
        format_benchmark_results(csv_path)

def test_format_tokenizer_results(tmp_path):
    from experiments.evaluate.analysis.generate_report import (
        format_tokenizer_results,
    )
    stats = {
        "documents": 2,
        "characters": 100,
        "utf8_bytes": 110,
        "tokens": 30,
        "tokens_per_character": 0.3,
        "tokens_per_byte": 30 / 110,
        "characters_per_token": 100 / 30,
        "word_fertility": 1.5,
        "fraction_documents_over_2048": 0.0,
        "roundtrip_failures": 0,
        "document_length_tokens": {
            "mean": 15,
            "median": 15,
            "p90": 20,
            "p99": 22,
            "max": 23,
        },
    }
    json_path = tmp_path / "tokenizer_stats.json"
    json_path.write_text(
        json.dumps({
            "it_dev": stats,
            "en_reference": stats,
        }),
        encoding="utf-8",
    )

    markdown = format_tokenizer_results(json_path)

    assert "## Tokenizer statistics" in markdown
    assert "IT dev" in markdown
    assert "EN reference" in markdown
    assert "Tokens per character" in markdown
    assert "Word fertility" in markdown
    assert "| p90 |" in markdown
    assert "ByteLevel BPE" in markdown


def test_generate_complete_track_f_report(
    tmp_path, monkeypatch
):
    benchmark_csv = tmp_path / "benchmarks.csv"
    with benchmark_csv.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment_id",
                "evaluation_kind",
                "language",
                "task",
                "metric",
                "value",
                "stderr",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "experiment_id": "baseline",
            "evaluation_kind": "scientific_full",
            "language": "en",
            "task": "hellaswag",
            "metric": "acc",
            "value": 0.42,
            "stderr": 0.01,
        })

    tokenizer_json = tmp_path / "tokenizer_stats.json"

    stats = {
        "documents": 2,
        "characters": 100,
        "utf8_bytes": 110,
        "tokens": 30,
        "tokens_per_character": 0.3,
        "tokens_per_byte": 30 / 110,
        "characters_per_token": 100 / 30,
        "word_fertility": 1.5,
        "fraction_documents_over_2048": 0.0,
        "roundtrip_failures": 0,
        "document_length_tokens": {
            "mean": 15,
            "median": 15,
            "p90": 20,
            "p99": 22,
            "max": 23,
        },
    }

    tokenizer_json.write_text(
        json.dumps({
            "it_dev": stats,
            "en_reference": stats,
        }),
        encoding="utf-8",
    )

    def fake_generate_loss_report(summary_path, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "loss_comparison.csv"

        csv_path.write_text(
            "checkpoint,it_ce,en_ce,it_ppl,en_ppl,"
            "delta_it_ce,delta_en_ce\n"
            "baseline,2.1,2.5,8.16,12.18,0.0,0.0\n",
            encoding="utf-8",
        )

        return {
            "csv": csv_path,
            "plots": {},
            "checkpoint_count": 1,
        }

    monkeypatch.setattr(
        generate_report,
        "generate_loss_report",
        fake_generate_loss_report,
    )

    output_dir = tmp_path / "report"

    result = generate_track_f_report(
        summary_path=tmp_path / "summary.json",
        benchmark_csv=benchmark_csv,
        tokenizer_json=tokenizer_json,
        output_dir=output_dir,
    )

    assert result["report"].is_file()

    markdown = result["report"].read_text(
        encoding="utf-8"
    )

    assert "# Track F" in markdown
    assert "## Question and claim" in markdown
    assert "## Method" in markdown
    assert "## Reproduction" in markdown
    assert "## Results" in markdown
    assert "## Interpretation" in markdown
    assert "## Cost and limitations" in markdown
    assert "## Artifact index and references" in markdown

    assert "### CE/PPL comparison" in markdown
    assert "## Benchmark results" in markdown
    assert "## Tokenizer statistics" in markdown

    assert "baseline" in markdown
    assert "0.4200" in markdown
    assert "Tokens per character" in markdown

    assert result["benchmark_plots"]
    assert all(
        path.is_file()
        for path in result["benchmark_plots"].values()
    )
