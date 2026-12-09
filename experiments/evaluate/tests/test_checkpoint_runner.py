import json
import pytest
from experiments.evaluate import checkpoint_runner

@pytest.fixture
def prepared_runner(tmp_path, monkeypatch):
    en_dir = tmp_path / "english"
    it_dir = tmp_path / "italian"
    en_dir.mkdir()
    it_dir.mkdir()

    output_root = tmp_path / "results"

    names = (
        "baseline",
        "run_a_best",
        "run_a_final",
        "run_b_best",
        "run_b_final",
    )

    checkpoints = {}
    for name in names:
        path = tmp_path / f"{name}.pt"
        path.write_bytes(b"synthetic-checkpoint")
        checkpoints[name] = path

    monkeypatch.setattr(
        checkpoint_runner,
        "load_metadata",
        lambda path: {"files": {"val_it.bin": 2052}},
    )

    calls = []

    def fake_evaluate_losses(**kwargs):
        calls.append(kwargs)

        out = kwargs["output_dir"]

        (out / "english_loss.json").write_text(
            json.dumps({"loss": 2.0}),
            encoding="utf-8",
        )
        (out / "italian_loss.json").write_text(
            json.dumps({"loss": 1.5}),
            encoding="utf-8",
        )


        return {
            "en": {
                "loss": 2.0,
                "perplexity": 7.389,
                "validation_sha256": "english-frozen-hash",
                "validation_tokens": 262144,
            },
            "it": {
                "loss": 1.5,
                "perplexity": 4.482,
                "validation_sha256": "italian-dev-hash",
                "validation_tokens": 2051,
                "evaluated_targets": 2051,
            },
        }


    monkeypatch.setattr(
        checkpoint_runner,
        "evaluate_losses",
        fake_evaluate_losses,
    )

    return checkpoints, en_dir, it_dir, output_root, calls


def test_evaluates_five_checkpoints(prepared_runner):
    checkpoints, en_dir, it_dir, output_root, calls = prepared_runner

    results = checkpoint_runner.evaluate_checkpoints(
        checkpoints,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        output_root=output_root,
    )

    assert set(results) == set(checkpoints)
    assert len(calls) == 5

    for name in checkpoints:
        run_dir = output_root / name

        assert (run_dir / "result.json").is_file()
        assert (run_dir / "english_loss.json").is_file()
        assert (run_dir / "italian_loss.json").is_file()

        assert results[name]["en"]["loss"] == 2.0
        assert results[name]["it"]["loss"] == 1.5
        assert results[name]["it"]["evaluated_targets"] == 2051

    assert (output_root / "summary.json").is_file()

    summary = json.loads(
        (output_root / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(summary) == set(checkpoints)

    for call in calls:
        assert call["italian_target_count"] == 2051
        assert call["batch_size"] == 4


def test_rejects_missing_checkpoint(prepared_runner):
    checkpoints, en_dir, it_dir, output_root, _ = prepared_runner

    checkpoints["run_a_best"] = output_root / "missing.pt"

    with pytest.raises(FileNotFoundError):
        checkpoint_runner.evaluate_checkpoints(
            checkpoints,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            output_root=output_root,
        )

    assert not output_root.exists()


def test_rejects_existing_output_directory(prepared_runner):
    checkpoints, en_dir, it_dir, output_root, _ = prepared_runner

    output_root.mkdir()

    with pytest.raises(FileExistsError):
        checkpoint_runner.evaluate_checkpoints(
            checkpoints,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            output_root=output_root,
        )


def test_rejects_unsafe_checkpoint_name(prepared_runner):
    checkpoints, en_dir, it_dir, output_root, _ = prepared_runner

    checkpoints["../outside"] = checkpoints["baseline"]

    with pytest.raises(ValueError, match="Invalid checkpoint name"):
        checkpoint_runner.evaluate_checkpoints(
            checkpoints,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            output_root=output_root,
        )

    assert not output_root.exists()


def test_runner_results_are_comparable(prepared_runner, monkeypatch):
    """Runner output must be consumable by the comparison module."""
    from experiments.evaluate.analysis.compare_losses import compare_losses

    checkpoints, en_dir, it_dir, output_root, _ = prepared_runner


    def fake_evaluate_with_metadata(**kwargs):
        return {
            "en": {
                "loss": 3.0,
                "perplexity": 20.085,
                "validation_sha256": "english-frozen-hash",
                "validation_tokens": 262144,
            },
            "it": {
                "loss": 4.0,
                "perplexity": 54.598,
                "validation_sha256": "italian-dev-hash",
                "validation_tokens": kwargs["italian_target_count"],
                "evaluated_targets": kwargs["italian_target_count"],
            },
        }


    monkeypatch.setattr(
        checkpoint_runner,
        "evaluate_losses",
        fake_evaluate_with_metadata,
    )

    checkpoint_runner.evaluate_checkpoints(
        checkpoints,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        output_root=output_root,
    )

    csv_path = output_root / "comparison.csv"

    rows = compare_losses(output_root / "summary.json", csv_path)

    assert len(rows) == 5
    assert csv_path.is_file()
    assert all(row["delta_it_ce"] == 0.0 for row in rows)
    assert all(row["delta_en_ce"] == 0.0 for row in rows)

def test_normalizes_real_scorer_fields():
    from experiments.evaluate.checkpoint_runner import (
        normalize_loss_report,
    )

    english = {
        "loss": 3.1,
        "perplexity": 22.20,
        "validation_sha256": "en-frozen-hash",
        "validation_tokens": 262144,
    }

    italian = {
        "loss": 4.4,
        "perplexity": 81.45,
        "validation_sha256": "it-dev-hash",
        "validation_tokens": 2000000,
        "evaluated_targets": 2000000,
    }

    en_result = normalize_loss_report(english, "en")
    it_result = normalize_loss_report(italian, "it")

    assert en_result["data_sha256"] == "en-frozen-hash"
    assert en_result["evaluated_targets"] == 262144
    assert en_result["language"] == "en"
    assert en_result["split"] == "frozen"

    assert it_result["data_sha256"] == "it-dev-hash"
    assert it_result["evaluated_targets"] == 2000000
    assert it_result["language"] == "it"
    assert it_result["split"] == "dev"

    # Original scorer fields remain available.
    assert en_result["validation_sha256"] == "en-frozen-hash"
    assert it_result["validation_tokens"] == 2000000


def test_rejects_missing_scorer_hash():
    import pytest
    from experiments.evaluate.checkpoint_runner import (
        normalize_loss_report,
    )

    report = {
        "loss": 3.1,
        "perplexity": 22.20,
        "validation_tokens": 262144,
    }

    with pytest.raises(ValueError, match="Missing en scorer field"):
        normalize_loss_report(report, "en")


@pytest.mark.parametrize(
    "actual,expected,status",
    [
        (2_000_000, 2_000_000, "full"),
        (262_144, 2_000_000, "partial"),
        (2_051, 2_000_000, "partial"),
        (262_144, 262_144, "full"),
    ],
)
def test_classifies_target_coverage(actual, expected, status):
    report = {
        "evaluated_targets": actual,
        "loss": 3.0,
    }

    result = checkpoint_runner.classify_target_coverage(
        report, expected
    )

    assert result["coverage"] == status
    assert result["expected_full_targets"] == expected
    assert result["evaluated_targets"] == actual


def test_rejects_coverage_above_full_target_count():
    report = {"evaluated_targets": 2_000_001}

    with pytest.raises(ValueError, match="full coverage"):
        checkpoint_runner.classify_target_coverage(
            report, 2_000_000
        )
