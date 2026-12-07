
"""Tests for checkpoint loss evaluation orchestration."""

import json

from experiments.evaluate import evaluation


def test_evaluate_losses_forwards_italian_targets(
    tmp_path, monkeypatch
):
    """Check that Italian coverage reaches the checkpoint scorer."""

    en_dir = tmp_path / "english"
    it_dir = tmp_path / "italian"
    output_dir = tmp_path / "results"

    en_dir.mkdir()
    it_dir.mkdir()
    output_dir.mkdir()

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    # Avoid requiring the official datasets in this unit test.
    monkeypatch.setattr(
        evaluation,
        "validation_files",
        lambda path: (path / "val_l2.bin", "en-sha"),
    )
    monkeypatch.setattr(
        evaluation,
        "italian_validation_files",
        lambda path: (path / "val_it.bin", "it-sha"),
    )

    calls = []

    def fake_subprocess_run(command, **kwargs):
        calls.append(("english", command))

        (output_dir / "english_loss.json").write_text(
            json.dumps({"loss": 2.0, "perplexity": 7.389}),
            encoding="utf-8",
        )

    def fake_italian_checkpoint(**kwargs):
        calls.append(("italian", kwargs))

        return {
            "loss": 1.5,
            "perplexity": 4.482,
            "evaluated_targets": kwargs["target_count"],
        }

    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        fake_subprocess_run,
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate_italian_checkpoint",
        fake_italian_checkpoint,
    )

    result = evaluation.evaluate_losses(
        checkpoint=checkpoint,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        output_dir=output_dir,
        batch_size=2,
        device_spec="cpu",
        dtype_spec="fp32",
        italian_target_count=2051,
    )

    assert result["en"]["loss"] == 2.0
    assert result["it"]["loss"] == 1.5
    assert result["it"]["evaluated_targets"] == 2051

    assert calls[0][0] == "english"
    assert calls[1][0] == "italian"

    italian_kwargs = calls[1][1]
    assert italian_kwargs["target_count"] == 2051
    assert italian_kwargs["batch_size"] == 2

    saved = json.loads(
        (output_dir / "italian_loss.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved["evaluated_targets"] == 2051
