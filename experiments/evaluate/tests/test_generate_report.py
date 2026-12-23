import hashlib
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
from experiments.evaluate.analysis.generate_report import (
    format_evaluation_status,
)
from pathlib import Path
from experiments.evaluate.analysis.generate_report import (
    format_tokenizer_provenance,
)
import sys
import math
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
        "words": 20,
        "word_splits": {
            "one_token": 0.6,
            "two_tokens": 0.3,
            "three_or_more_tokens": 0.1,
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
        "words": 20,
        "word_splits": {
            "one_token": 0.6,
            "two_tokens": 0.3,
            "three_or_more_tokens": 0.1,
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

    status_csv = tmp_path / "evaluation_status.csv"
    with status_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "run_id",
                "experiment_id",
                "status",
                "evaluation_kind",
                "en_coverage",
                "it_coverage",
                "en_targets",
                "it_targets",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "run_id": "synthetic_failed_run",
            "experiment_id": "run_a",
            "status": "failed",
            "evaluation_kind": "scientific_full",
            "en_coverage": "unknown",
            "it_coverage": "unknown",
            "en_targets": "",
            "it_targets": "",
            "reason": "Synthetic evaluation failure",
        })

    provenance_path = tmp_path / "tokenizer_provenance.json"
    provenance_entry = {
        "raw_path": "/synthetic/raw.jsonl.gz",
        "raw_sha256": "a" * 64,
        "tokenizer_path": "/synthetic/tokenizer.json",
        "tokenizer_sha256": "b" * 64,
        "sampling": {
            "method": "all_documents_in_saved_raw_split",
            "document_limit": None,
        },
    }
    provenance_path.write_text(
        json.dumps({
            "it_dev": {
                **provenance_entry,
                "source_role": "it_dev",
            },
            "en_reference": {
                **provenance_entry,
                "source_role": "en_reference",
            },
        }),
        encoding="utf-8",
    )

    output_dir = tmp_path / "report"

    result = generate_track_f_report(
        summary_path=tmp_path / "summary.json",
        benchmark_csv=benchmark_csv,
        tokenizer_json=tokenizer_json,
        output_dir=output_dir,
        status_csv=status_csv,
        tokenizer_provenance_json=provenance_path,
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
    assert "## Evaluation execution status" in markdown
    assert "synthetic_failed_run" in markdown
    assert "Synthetic evaluation failure" in markdown
    assert "## Data and tokenizer provenance" in markdown
    assert "Raw SHA-256" in markdown
    assert "Tokenizer SHA-256" in markdown
    assert "a" * 64 in markdown
    assert "b" * 64 in markdown
    assert "no subsampling" in markdown

def test_format_evaluation_status(tmp_path):
    from experiments.evaluate.analysis.generate_report import (
        format_evaluation_status,
    )

    csv_path = tmp_path / "evaluation_status.csv"

    fields = [
        "run_id", "experiment_id", "status",
        "evaluation_kind", "en_coverage", "it_coverage",
        "en_targets", "it_targets", "reason",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "run_id": "run_a",
            "experiment_id": "run_a",
            "status": "incomplete",
            "evaluation_kind": "scientific_full",
            "en_coverage": "full",
            "it_coverage": "partial",
            "en_targets": 262144,
            "it_targets": 262144,
            "reason": "Scientific evaluation has partial CE coverage",
        })
        writer.writerow({
            "run_id": "run_b",
            "experiment_id": "run_b",
            "status": "failed",
            "evaluation_kind": "exploratory",
            "en_coverage": "unknown",
            "it_coverage": "unknown",
            "en_targets": "",
            "it_targets": "",
            "reason": "RuntimeError",
        })

    result = format_evaluation_status(csv_path)

    assert "## Evaluation execution status" in result
    assert "run_a" in result
    assert "partial" in result
    assert "run_b" in result
    assert "failed" in result
    assert "RuntimeError" in result

def test_format_benchmark_results_preserves_n_examples(tmp_path):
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
            "n_examples": 1024,
        },
        {
            "experiment_id": "run_a",
            "evaluation_kind": "exploratory",
            "language": "it",
            "task": "hellaswag_ita",
            "metric": "acc_norm",
            "value": 0.48,
            "stderr": "",
            "n_examples": "",
        },
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown = format_benchmark_results(csv_path)

    assert "N examples" in markdown
    assert "| 0.0100 | 1024 |" in markdown
    assert "| N/A | N/A |" in markdown


def test_tokenizer_report_word_segmentation(tmp_path):
    stats = {
        "documents": 2,
        "characters": 100,
        "utf8_bytes": 110,
        "tokens": 30,
        "tokens_per_character": 0.3,
        "tokens_per_byte": 30 / 110,
        "characters_per_token": 100 / 30,
        "word_fertility": 1.5,
        "words": 20,
        "word_splits": {
            "one_token": 0.6,
            "two_tokens": 0.3,
            "three_or_more_tokens": 0.1,
        },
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

    path = tmp_path / "tokenizer_stats.json"
    path.write_text(
        json.dumps({
            "it_dev": stats,
            "en_reference": stats,
        }),
        encoding="utf-8",
    )

    markdown = format_tokenizer_results(path)

    assert "### Word segmentation" in markdown
    assert "| Words | 20 | 20 |" in markdown
    assert "| One token | 0.6000 | 0.6000 |" in markdown
    assert "| Two tokens | 0.3000 | 0.3000 |" in markdown
    assert "| Three or more tokens | 0.1000 | 0.1000 |" in markdown

def test_format_tokenizer_provenance(tmp_path):
    entry = {
        "raw_path": "/synthetic/raw.jsonl.gz",
        "raw_sha256": "a" * 64,
        "tokenizer_path": "/synthetic/tokenizer.json",
        "tokenizer_sha256": "b" * 64,
        "sampling": {
            "method": "all_documents_in_saved_raw_split",
            "document_limit": None,
        },
    }

    path = tmp_path / "tokenizer_provenance.json"
    path.write_text(
        json.dumps({
            "it_dev": {**entry, "source_role": "it_dev"},
            "en_reference": {
                **entry,
                "source_role": "en_reference",
            },
        }),
        encoding="utf-8",
    )

    markdown = format_tokenizer_provenance(path)

    assert "## Data and tokenizer provenance" in markdown
    assert "Raw SHA-256" in markdown
    assert "Tokenizer SHA-256" in markdown
    assert "a" * 64 in markdown
    assert "b" * 64 in markdown
    assert "no subsampling" in markdown

def test_generate_report_cli_with_training_curves(
    tmp_path, monkeypatch
):
    summary_path = tmp_path / "summary.json"
    benchmark_csv = tmp_path / "benchmarks.csv"
    tokenizer_json = tmp_path / "tokenizer.json"
    curves_csv = tmp_path / "training_curves.csv"
    output_dir = tmp_path / "report"
    calls = []
    def fake_complete_report(**kwargs):
        calls.append(kwargs)
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        report = output / "TECHNICAL_REPORT.md"
        report.write_text(
            "# Track F scientific report\n",
            encoding="utf-8",
        )
        return {
            "report": report,
            "loss_outputs": {"csv": output / "loss_comparison.csv"},
            "benchmark_plots": {},
        }
    monkeypatch.setattr(
        generate_report,
        "generate_track_f_report",
        fake_complete_report,
    )
    fields = [
        "run_role",
        "segment_id",
        "experiment_id",
        "training_run_id",
        "language",
        "split",
        "cpt_tokens_total",
        "loss",
        "perplexity",
        "evaluated_targets",
        "protocol_id",
        "data_sha256",
    ]
    with curves_csv.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for language, split, targets in (
            ("it", "dev", 2_000_000),
            ("en", "frozen", 262_144),
        ):
            for experiment, tokens, loss in (
                ("baseline", 0, 3.2),
                ("run_a", 50_000_000, 3.0),
                ("run_b", 50_000_000, 3.1),
            ):
                writer.writerow({
                    "run_role": experiment,
                    "segment_id": 0,
                    "experiment_id": experiment,
                    "training_run_id": experiment,
                    "language": language,
                    "split": split,
                    "cpt_tokens_total": tokens,
                    "loss": loss,
                    "perplexity": math.exp(loss),
                    "evaluated_targets": targets,
                    "protocol_id": "track-f-evaluation-v2",
                    "data_sha256": f"{language}_synthetic_hash",
                })

    metadata = {
        "schema_version": 1,
        "csv_sha256": hashlib.sha256(curves_csv.read_bytes()).hexdigest(),
        "trajectories": {
            experiment: {
                "experiment_id": experiment,
                "training_run_id": experiment,
                "status": "partial",
                "observed_through": 50_000_000,
                "training_reached": 50_000_000,
                "final_budget": 1_500_000_000,
                "monitoring_interval": 50_000_000,
                "warmup_targets": 10_000_000,
                "cooldown_targets": 100_000_000,
                "missing_monitoring_targets": [],
                "optimizer": {"lr": 0.0006, "muon_lr": 0.0008},
            }
            for experiment in ("run_a", "run_b")
        },
    }
    curves_csv.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_report",
            "--summary", str(summary_path),
            "--output", str(output_dir),
            "--benchmark-csv", str(benchmark_csv),
            "--tokenizer-json", str(tokenizer_json),
            "--training-curves-csv", str(curves_csv),
        ],
    )

    generate_report.main()
    assert len(calls) == 1
    assert calls[0]["summary_path"] == summary_path
    report_path = output_dir / "TECHNICAL_REPORT.md"
    markdown = report_path.read_text(encoding="utf-8")
    assert "## Continued pretraining learning curves" in markdown
    for language in ("it", "en"):
        for metric in ("loss", "perplexity"):
            filename = (
                f"{language}_{metric}_vs_cpt_tokens.png"
            )
            relative = f"training_curves/{filename}"

            assert relative in markdown

            image = output_dir / relative
            assert image.is_file()
            assert image.read_bytes().startswith(
                b"\x89PNG\r\n\x1a\n"
            )
