import json
import pytest
from experiments.evaluate.analysis.build_loss_summary import (
    build_loss_summary,
)
from experiments.evaluate.analysis.compare_losses import compare_losses
from experiments.evaluate.protocol import load_protocol

def test_build_loss_summary_and_compare_losses(tmp_path):
    protocol = load_protocol()
    sources = {}

    for name, loss_value in (
        ("baseline", 3.0),
        ("run_a", 2.8),
        ("run_b", 2.9),
    ):
        run_dir = tmp_path / name
        run_dir.mkdir()
        sources[name] = run_dir

        run = {
            "run_id": f"{name}_attempt",
            "status": "completed",
            "evaluation_kind": "scientific_full",
            "checkpoint_sha256": name + "_checkpoint_hash",
        }
        evaluation = {
            "experiment_id": name,
            "run_id": f"{name}_attempt",
            "evaluation_kind": "scientific_full",
            "protocol_id": protocol["protocol_id"],
            "checkpoint": f"/synthetic/{name}.pt",
            "checkpoint_sha256": name + "_checkpoint_hash",
            "tokenizer_sha256": "shared_tokenizer_hash",
            "loss_execution": {
                "en": {
                    "split": "frozen",
                    "data_sha256": "shared_english_data_hash",
                    "evaluated_targets": protocol[
                        "english_frozen_targets"
                    ],
                    "device": "cuda:0",
                    "dtype": "torch.bfloat16",
                    "attention_backend": "flash",
                    "loss_backend": "liger",
                },
                "it": {
                    "split": "dev",
                    "data_sha256": "shared_italian_data_hash",
                    "evaluated_targets": protocol[
                        "it_dev_full_targets"
                    ],
                    "device": "cuda:0",
                    "dtype": "torch.bfloat16",
                    "attention_backend": "flash",
                    "loss_backend": "liger",
                },
            },
            "loss": {
                "en": {
                    "loss": loss_value + 0.5,
                    "perplexity": 30.0,
                    "validation_sha256": "shared_english_data_hash",
                    "validation_tokens": protocol[
                        "english_frozen_targets"
                    ],
                    "device": "cuda:0",
                    "dtype": "torch.bfloat16",
                    "attention_backend": "flash",
                    "loss_backend": "liger",
                },
                "it": {
                    "loss": loss_value,
                    "perplexity": 20.0,
                    "validation_sha256": "shared_italian_data_hash",
                    "evaluated_targets": protocol[
                        "it_dev_full_targets"
                    ],
                    "device": "cuda:0",
                    "dtype": "torch.bfloat16",
                    "attention_backend": "flash",
                    "loss_backend": "liger",
                },
            },
            "en": {"benchmark": "synthetic-english"},
            "it": {"benchmark": "synthetic-italian"},
        }

        (run_dir / "run.json").write_text(
            json.dumps(run), encoding="utf-8"
        )
        (run_dir / "evaluation.json").write_text(
            json.dumps(evaluation), encoding="utf-8"
        )
    summary_path = tmp_path / "summary.json"
    summary = build_loss_summary(sources, summary_path)

    assert summary_path.is_file()
    assert set(summary) == {"baseline", "run_a", "run_b"}
    assert summary["baseline"]["en"]["split"] == "frozen"
    assert summary["baseline"]["it"]["split"] == "dev"
    assert summary["run_a"]["it"]["coverage"] == "full"
    assert summary["run_b"]["en"]["coverage"] == "full"
    assert summary["baseline"]["it"]["loss"] == 3.0

    rows = compare_losses(
        summary_path, tmp_path / "comparison.csv"
    )

    assert len(rows) == 3
    assert {row["checkpoint"] for row in rows} == {
        "baseline", "run_a", "run_b"
    }


@pytest.mark.parametrize("invalid_status", [
    "failed",
    "interrupted",
    "running",
])
def test_build_loss_summary_rejects_unfinished_runs(
    tmp_path, invalid_status
):
    protocol = load_protocol()
    run_dir = tmp_path / "baseline"
    run_dir.mkdir()

    (run_dir / "run.json").write_text(
        json.dumps({
            "run_id": "baseline_attempt",
            "status": invalid_status,
            "evaluation_kind": "scientific_full",
            "checkpoint_sha256": "hash",
        }),
        encoding="utf-8",
    )
    (run_dir / "evaluation.json").write_text(
        json.dumps({
            "run_id": "baseline_attempt",
            "evaluation_kind": "scientific_full",
            "checkpoint_sha256": "hash",
            "protocol_id": protocol["protocol_id"],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not completed"):
        build_loss_summary(
            {"baseline": run_dir},
            tmp_path / "summary.json",
        )
