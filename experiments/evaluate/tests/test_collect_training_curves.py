import csv
import json
import math
from experiments.evaluate.analysis.collect_training_curves import (
    collect_training_curves,
)
import pytest
from experiments.evaluate.analysis import collect_training_curves as module
from experiments.evaluate.analysis.plot_training_curves import (
    plot_training_curves,
)
def test_collect_training_curves_from_validation_events(tmp_path):
    protocol_id = "track-f-evaluation-v2"
    base_hash = "a" * 64
    summary = {
        "baseline": {
            "run_id": "original_evaluation",
            "evaluation_kind": "scientific_full",
            "protocol_id": protocol_id,
            "checkpoint_sha256": base_hash,
            "source_evaluation": "/synthetic/baseline/evaluation.json",
            "it": {
                "split": "dev",
                "coverage": "full",
                "loss": 3.2,
                "perplexity": math.exp(3.2),
                "evaluated_targets": 2_000_000,
                "data_sha256": "it_dataset_hash",
                "dtype": "torch.bfloat16",
                "loss_backend": "liger",
            },
            "en": {
                "split": "frozen",
                "coverage": "full",
                "loss": 3.5,
                "perplexity": math.exp(3.5),
                "evaluated_targets": 262_144,
                "data_sha256": "en_dataset_hash",
                "dtype": "torch.bfloat16",
                "loss_backend": "liger",
            },
        }
    }

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(summary), encoding="utf-8"
    )

    training_dirs = {}
    for experiment_id, include_english in (
        ("run_a", False),
        ("run_b", True),
    ):
        run_dir = tmp_path / experiment_id
        run_dir.mkdir()
        training_dirs[experiment_id] = run_dir

        config = {
            "experiment_id": experiment_id,
            "base_checkpoint_sha256": base_hash,
            "final_budget": 1_500_000_000,
            "monitoring_interval": 50_000_000,
            "warmup_targets": 10_000_000,
            "cooldown_targets": 100_000_000,
            "optimizer": {"lr": 0.0006, "muon_lr": 0.0008},
            "include_english": include_english,
        }

        (run_dir / "resolved_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )

        counts = (
            {"total": 50_000_000, "it": 50_000_000, "en": 0}
            if not include_english
            else {
                "total": 50_000_000,
                "it": 37_500_000,
                "en": 12_500_000,
            }
        )
        event = {
            "event": "validation",
            "run_id": experiment_id,
            "consumed_tokens": counts,
            "completed_optimizer_steps": 100,
            "it": {
                "language": "it",
                "split": "dev",
                "loss": 3.0,
                "perplexity": math.exp(3.0),
                "evaluated_targets": 2_000_000,
                "data_sha256": "it_dataset_hash",
                "protocol_id": protocol_id,
                "full_vocabulary": True,
                "dtype": "torch.bfloat16",
                "backend": "liger",
            },
            "en": {
                "language": "en",
                "split": "frozen",
                "loss": 3.6,
                "perplexity": math.exp(3.6),
                "evaluated_targets": 262_144,
                "data_sha256": "en_dataset_hash",
                "protocol_id": protocol_id,
                "full_vocabulary": True,
                "dtype": "torch.bfloat16",
                "backend": "liger",
            },
        }
        records = [
            {
                "event": "train_replay",
                "run_id": experiment_id,
            },
            event,
        ]
        (run_dir / "training.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
    output_csv = tmp_path / "training_curves.csv"
    rows = collect_training_curves(
        summary_path,
        training_dirs,
        output_csv,
    )

    assert len(rows) == 6
    baseline_rows = [
        row for row in rows
        if row["experiment_id"] == "baseline"
    ]
    assert len(baseline_rows) == 2
    assert all(
        row["cpt_tokens_total"] == 0
        for row in baseline_rows
    )

    run_a_rows = [
        row for row in rows
        if row["experiment_id"] == "run_a"
    ]
    assert len(run_a_rows) == 2
    assert all(
        row["cpt_tokens_total"] == 50_000_000
        and row["cpt_tokens_it"] == 50_000_000
        and row["cpt_tokens_en"] == 0
        for row in run_a_rows
    )

    run_b_rows = [
        row for row in rows
        if row["experiment_id"] == "run_b"
    ]
    assert len(run_b_rows) == 2
    assert all(
        row["cpt_tokens_it"] == 37_500_000
        and row["cpt_tokens_en"] == 12_500_000
        for row in run_b_rows
    )
    assert all(
        row["checkpoint_sha256"] == ""
        for row in run_a_rows + run_b_rows
    )
    with output_csv.open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    assert len(csv_rows) == 6
    assert set(row["language"] for row in csv_rows) == {"it", "en"}

    #generate the four learning-curve plots
    plot_dir = tmp_path / "plots"
    plots = plot_training_curves(output_csv, plot_dir)
    assert len(plots) == 4
    expected_files = {
        "it_loss_vs_cpt_tokens.png",
        "it_perplexity_vs_cpt_tokens.png",
        "en_loss_vs_cpt_tokens.png",
        "en_perplexity_vs_cpt_tokens.png",
    }
    assert {path.name for path in plots} == expected_files
    for path in plots:
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")



def test_collect_training_curves_rejects_duplicate_validation(
    tmp_path, monkeypatch
):
    original_collect = module.collect_training_curves
    captured = {}
    def intercept_collect(summary_path, training_dirs, output_csv):
        captured["summary_path"] = summary_path
        captured["training_dirs"] = training_dirs
        captured["output_csv"] = output_csv
        return original_collect(summary_path, training_dirs, output_csv)

    monkeypatch.setattr(module, "collect_training_curves", intercept_collect)
    test_collect_training_curves_from_validation_events(tmp_path)
    run_dir = tmp_path / "run_a"
    log_path = run_dir / "training.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    validation = json.loads(lines[-1])

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(validation) + "\n")

    with pytest.raises(ValueError, match="Duplicate validation"):
        original_collect(
            tmp_path / "summary.json",
            {
                "run_a": tmp_path / "run_a",
                "run_b": tmp_path / "run_b",
            },
            tmp_path / "duplicate_curves.csv",
        )

    assert not (tmp_path / "duplicate_curves.csv").exists()


def test_collect_training_curves_preserves_interrupted_run(tmp_path):
    test_collect_training_curves_from_validation_events(tmp_path)
    log_path = tmp_path / "run_a" / "training.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()

    train_update = {
        "event": "train",
        "run_id": "run_a",
        "consumed_tokens": {
            "total": 70_000_000,
            "it": 70_000_000,
            "en": 0,
        },
        "completed_optimizer_steps": 140,
    }

    log_path.write_text(
        "\n".join(lines + [json.dumps(train_update)]) + "\n",
        encoding="utf-8",
    )

    rows = collect_training_curves(
        tmp_path / "summary.json",
        {
            "run_a": tmp_path / "run_a",
            "run_b": tmp_path / "run_b",
        },
        tmp_path / "interrupted_curves.csv",
    )

    run_a_rows = [
        row for row in rows
        if row["experiment_id"] == "run_a"
    ]

    assert len(run_a_rows) == 2
    assert {
        row["cpt_tokens_total"] for row in run_a_rows
    } == {50_000_000}

    assert not any(
        row["cpt_tokens_total"] in {
            70_000_000, 1_500_000_000
        }
        for row in rows
    )

def test_training_curves_can_be_embedded_in_report(tmp_path):
    test_collect_training_curves_from_validation_events(tmp_path)
    csv_path = tmp_path / "training_curves.csv"
    output_dir = tmp_path / "report"
    curve_dir = output_dir / "training_curves"
    plots = plot_training_curves(csv_path, curve_dir)
    report_path = output_dir / "TECHNICAL_REPORT.md"
    lines = ["# Scientific evaluation report", ""]

    for plot in plots:
        relative_path = plot.relative_to(output_dir)
        lines.append(
            f"![{plot.stem}]({relative_path.as_posix()})"
        )
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    report = report_path.read_text(encoding="utf-8")
    assert len(plots) == 4
    for plot in plots:
        relative_path = plot.relative_to(output_dir)
        assert (
            f"({relative_path.as_posix()})" in report
        )
        assert plot.is_file()
