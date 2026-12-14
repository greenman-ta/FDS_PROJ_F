import json

import pytest
from experiments.evaluate import evaluation

def test_evaluate_losses_forwards_italian_targets(
    tmp_path, monkeypatch
):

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
        lambda path, split="dev": (path / "val_it.bin", "it-sha"),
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

@pytest.mark.parametrize("missing_package", [None, "transformers"])
def test_evaluate_model_forwards_full_italian_coverage(
    tmp_path, monkeypatch, missing_package
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    en_dir = tmp_path / "english"
    it_dir = tmp_path / "italian"
    output_dir = tmp_path / "results"

    en_dir.mkdir()
    it_dir.mkdir()

    # Avoid real dataset and tokenizer validation.
    monkeypatch.setattr(
        evaluation,
        "validation_files",
        lambda path: (path / "val_l2.bin", "english-hash"),
    )
    monkeypatch.setattr(
        evaluation,
        "italian_validation_files",
        lambda path: (path / "val_it.bin", "italian-hash"),
    )
    monkeypatch.setattr(
        evaluation,
        "verify_tokenizer_reference",
        lambda path: "tokenizer-hash",
    )
    monkeypatch.setattr(
        evaluation,
        "sha256_file",
        lambda path: "checkpoint-hash",
    )
    def fake_version(package):
        if package == missing_package:
            raise evaluation.PackageNotFoundError(package)
        return "test-version"

    monkeypatch.setattr(evaluation, "version", fake_version)
    monkeypatch.setattr(
        evaluation.platform,
        "platform",
        lambda: "synthetic-test-platform",
    )

    calls = []

    def fake_evaluate_losses(**kwargs):
        calls.append(kwargs)

        return {
            "en": {
                "loss": 3.0,
                "perplexity": 20.085,
                "validation_tokens": 262144,
                "validation_sha256": "english-hash",
                "device": "cpu",
                "dtype": "torch.float32",
                "attention_backend": "sdpa",
                "loss_backend": "chunked",
            },
            "it": {
                "loss": 4.0,
                "perplexity": 54.598,
                "evaluated_targets": kwargs["italian_target_count"],
                "validation_sha256": "italian-hash",
                "device": "cpu",
                "dtype": "torch.float32",
                "attention_backend": "sdpa",
                "loss_backend": "chunked",
            },
        }

    english_commands = []

    from experiments.evaluate.protocol import load_protocol
    protocol = load_protocol()
    def fake_benchmark_report(language):
        return {
            "zero_shot": True,
            "limit": None,
            "results": {
                task["task"]: {
                    "acc,none": 0.42,
                    "acc_norm,none": 0.45,
                }
                for task in protocol["benchmark_tasks"][language]
            },
        }

    def fake_subprocess_run(command, **kwargs):
        english_commands.append(command)
        (output_dir / "english.json").write_text(
            json.dumps(fake_benchmark_report("en")),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        evaluation,
        "evaluate_losses",
        fake_evaluate_losses,
    )
    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        fake_subprocess_run,
    )
    italian_benchmark_calls = []
    def fake_evaluate_italian(**kwargs):
        italian_benchmark_calls.append(kwargs)
        return fake_benchmark_report("it")

    monkeypatch.setattr(
        evaluation,
        "evaluate_italian",
        fake_evaluate_italian,
    )
    monkeypatch.setattr(
        evaluation,
        "format_results",
        lambda report: "Synthetic benchmark results",
    )

    result = evaluation.evaluate_model(
        checkpoint=checkpoint,
        data_dir=en_dir,
        italian_data_dir=it_dir,
        output_dir=output_dir,
        experiment_id="test_full_it",
        italian_target_count=2_000_000,
        loss_device="cpu",
        loss_dtype="fp32",
        scientific=True,
    )

    assert len(calls) == 1
    assert calls[0]["italian_target_count"] == 2_000_000

    assert result["loss"]["en"]["validation_tokens"] == 262144
    assert result["loss"]["it"]["evaluated_targets"] == 2_000_000

    saved_report = json.loads(
        (output_dir / "evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    saved_metadata = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    assert saved_metadata["status"] == "completed"
    assert saved_metadata["environment"]["packages"] == {
        name: None if name == missing_package else "test-version"
        for name in ("torch", "numpy", "datasets", "tokenizers", "transformers", "lm_eval")
    }
    assert saved_report["loss"]["it"]["evaluated_targets"] == 2_000_000
    execution = saved_report["loss_execution"]

    assert execution["en"]["evaluated_targets"] == 262144
    assert execution["it"]["evaluated_targets"] == 2_000_000

    assert execution["en"]["data_sha256"] == "english-hash"
    assert execution["it"]["data_sha256"] == "italian-hash"

    assert execution["en"]["split"] == "frozen"
    assert execution["it"]["split"] == "dev"
    assert execution["en"]["device"] == "cpu"
    assert execution["it"]["device"] == "cpu"
    assert execution["en"]["dtype"] == "torch.float32"
    assert execution["it"]["loss_backend"] == "chunked"

    summary = (output_dir / "summary.txt").read_text(
        encoding="utf-8"
    )
    assert "IT targets: 2000000" in summary
    assert "EN targets: 262144" in summary


    assert len(english_commands) == 1
    command = english_commands[0]

    batch_index = command.index("--batch-size")
    assert command[batch_index + 1] == "8"
    assert "--limit" not in command

    assert len(italian_benchmark_calls) == 1
    assert italian_benchmark_calls[0]["batch_size"] == 8
    assert italian_benchmark_calls[0]["limit"] is None

    assert calls[0]["batch_size"] == 4
    assert calls[0]["italian_target_count"] == 2_000_000

    assert result["evaluation_kind"] == "scientific_full"
    assert saved_report["evaluation_kind"] == "scientific_full"



def test_italian_test_outputs_are_separate(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    en_dir = tmp_path / "english"
    it_dir = tmp_path / "italian"
    output_dir = tmp_path / "results"

    en_dir.mkdir()
    it_dir.mkdir()
    output_dir.mkdir()

    monkeypatch.setattr(
        evaluation,
        "validation_files",
        lambda path: (path / "val_l2.bin", "en-hash"),
    )
    monkeypatch.setattr(
        evaluation,
        "italian_validation_files",
        lambda path, split="dev": (
            path / ("test_it.bin" if split == "test" else "val_it.bin"),
            f"{split}-hash",
        ),
    )

    def fake_subprocess_run(command, **kwargs):
        (output_dir / "english_loss.json").write_text(
            json.dumps({
                "loss": 3.0,
                "perplexity": 20.085,
                "validation_tokens": 262144,
            }),
            encoding="utf-8",
        )

    def fake_italian_checkpoint(**kwargs):
        return {
            "split": kwargs["split"],
            "loss": 4.0,
            "perplexity": 54.598,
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

    # Existing dev report must be preserved.
    dev_path = output_dir / "italian_loss.json"
    dev_path.write_text(
        json.dumps({"split": "dev", "loss": 5.0}),
        encoding="utf-8",
    )

    result = evaluation.evaluate_losses(
        checkpoint=checkpoint,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        output_dir=output_dir,
        batch_size=2,
        device_spec="cpu",
        dtype_spec="fp32",
        italian_target_count=500,
        italian_split="test",
    )

    assert result["it"]["split"] == "test"
    assert result["it"]["evaluated_targets"] == 500

    test_path = output_dir / "italian_test_loss.json"
    assert test_path.is_file()
    assert (output_dir / "italian_test_loss.log").is_file()

    saved_dev = json.loads(dev_path.read_text(encoding="utf-8"))
    saved_test = json.loads(test_path.read_text(encoding="utf-8"))

    assert saved_dev == {"split": "dev", "loss": 5.0}
    assert saved_test["split"] == "test"
    assert saved_test["evaluated_targets"] == 500


def test_evaluate_italian_test_is_independent(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    italian_dir = tmp_path / "italian"
    italian_dir.mkdir()
    (italian_dir / "metadata.json").write_text(
        "{}",
        encoding="utf-8",
    )

    dev_output_dir = tmp_path / "dev_results"
    dev_output_dir.mkdir()
    dev_report = dev_output_dir / "italian_loss.json"
    en_report = dev_output_dir / "english_loss.json"
    output_dir = tmp_path / "test_results"

    dev_report.write_text("existing-dev", encoding="utf-8")
    en_report.write_text("existing-en", encoding="utf-8")

    calls = []

    monkeypatch.setattr(
        evaluation,
        "italian_validation_files",
        lambda path, split="dev": calls.append(
            ("validation", split)
        ),
    )


    def fake_italian_checkpoint(**kwargs):
        calls.append(("checkpoint", kwargs["split"]))
        return {
            "split": kwargs["split"],
            "loss": 2.0,
            "perplexity": 7.389,
            "evaluated_targets": kwargs["target_count"],
            "validation_tokens": kwargs["target_count"],
            "checkpoint_sha256": evaluation.sha256_file(checkpoint),
            "tokenizer_sha256": "b" * 64,
            "validation_sha256": "c" * 64,
            "batch_size": kwargs["batch_size"],
            "device": "cpu",
            "dtype": "torch.float32",
            "attention_backend": "sdpa",
            "loss_backend": "chunked",
            "full_vocabulary": True,
        }

    monkeypatch.setattr(
        evaluation,
        "evaluate_italian_checkpoint",
        fake_italian_checkpoint,
    )

    def unexpected_english(*args, **kwargs):
        raise AssertionError(
            "English evaluation must not run."
        )

    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        unexpected_english,
    )

    result = evaluation.evaluate_italian_test(
        checkpoint=checkpoint,
        italian_data_dir=italian_dir,
        output_dir=output_dir,
        target_count=500,
        batch_size=2,
        device_spec="cpu",
        dtype_spec="fp32",
    )

    assert result["split"] == "test"
    assert result["evaluated_targets"] == 500

    assert calls == [
        ("validation", "test"),
        ("checkpoint", "test"),
    ]

    assert (
        output_dir / "italian_test_loss.json"
    ).is_file()

    assert (
        output_dir / "italian_test_loss.log"
    ).is_file()

    assert dev_report.read_text(encoding="utf-8") == "existing-dev"
    assert en_report.read_text(encoding="utf-8") == "existing-en"


import pytest


@pytest.mark.parametrize(
    "en_targets,it_targets,expected_error",
    [
        (262143, 2000000, "EN coverage"),
        (262144, 1999999, "IT coverage"),
        (None, 2000000, "EN coverage"),
    ],
)
def test_rejects_incomplete_scientific_coverage(
    en_targets, it_targets, expected_error
):
    protocol = {
        "english_frozen_targets": 262144,
        "it_dev_full_targets": 2000000,
    }

    report = {
        "en": {"validation_tokens": en_targets},
        "it": {
            "evaluated_targets": it_targets,
            "split": "dev",
        },
    }

    with pytest.raises(ValueError, match=expected_error):
        evaluation.validate_scientific_coverage(report, protocol)


def test_accepts_complete_scientific_coverage():
    protocol = {
        "english_frozen_targets": 262144,
        "it_dev_full_targets": 2000000,
    }

    report = {
        "en": {"validation_tokens": 262144},
        "it": {
            "evaluated_targets": 2000000,
            "split": "dev",
        },
    }

    evaluation.validate_scientific_coverage(report, protocol)


def test_validates_complete_scientific_benchmarks():
    from experiments.evaluate.protocol import load_protocol

    protocol = load_protocol()

    def make_report(language):
        return {
            "zero_shot": True,
            "limit": None,
            "results": {
                task["task"]: {
                    "acc,none": 0.42,
                    "acc_norm,none": 0.45,
                }
                for task in protocol["benchmark_tasks"][language]
            },
        }

    evaluation.validate_scientific_benchmarks(
        make_report("en"),
        make_report("it"),
        protocol,
    )


@pytest.mark.parametrize(
    "problem,expected_error",
    [
        ("missing_task", "Missing EN benchmark"),
        ("missing_metric", "Invalid EN"),
        ("invalid_accuracy", "Invalid EN"),
        ("nan_accuracy", "Invalid EN"),
        ("fewshot", "zero-shot"),
        ("limited", "unlimited"),
    ],
)
def test_rejects_invalid_scientific_benchmarks(
    problem, expected_error
):
    from experiments.evaluate.protocol import load_protocol

    protocol = load_protocol()

    def make_report(language):
        return {
            "zero_shot": True,
            "limit": None,
            "results": {
                task["task"]: {
                    "acc,none": 0.42,
                    "acc_norm,none": 0.45,
                }
                for task in protocol["benchmark_tasks"][language]
            },
        }

    en_report = make_report("en")
    it_report = make_report("it")

    first_task = protocol["benchmark_tasks"]["en"][0]["task"]

    if problem == "missing_task":
        del en_report["results"][first_task]

    elif problem == "missing_metric":
        del en_report["results"][first_task]["acc_norm,none"]

    elif problem == "invalid_accuracy":
        en_report["results"][first_task]["acc,none"] = 1.5

    elif problem == "nan_accuracy":
        en_report["results"][first_task]["acc,none"] = float("nan")

    elif problem == "fewshot":
        en_report["zero_shot"] = False

    elif problem == "limited":
        it_report["limit"] = 100

    with pytest.raises(ValueError, match=expected_error):
        evaluation.validate_scientific_benchmarks(
            en_report,
            it_report,
            protocol,
        )


@pytest.mark.parametrize(
    "missing_field",
    [
        "validation_sha256",
        "device",
        "dtype",
        "attention_backend",
        "loss_backend",
    ],
)
def test_rejects_missing_scientific_loss_metadata(missing_field):
    scorer = {
        "validation_sha256": "synthetic-hash",
        "device": "cpu",
        "dtype": "torch.float32",
        "attention_backend": "sdpa",
        "loss_backend": "chunked",
    }

    report = {
        "en": dict(scorer),
        "it": dict(scorer),
    }

    del report["en"][missing_field]

    with pytest.raises(ValueError, match=missing_field):
        evaluation.validate_scientific_loss_metadata(report)

def test_italian_test_rejects_existing_output_directory(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    italian_dir = tmp_path / "italian"
    italian_dir.mkdir()
    (italian_dir / "metadata.json").write_text(
        "{}", encoding="utf-8"
    )

    output_dir = tmp_path / "existing_attempt"
    output_dir.mkdir()

    existing_result = output_dir / "italian_test_loss.json"
    existing_result.write_text(
        "previous-success", encoding="utf-8"
    )

    monkeypatch.setattr(
        evaluation,
        "italian_validation_files",
        lambda path, split="dev": None,
    )

    with pytest.raises(FileExistsError):
        evaluation.evaluate_italian_test(
            checkpoint=checkpoint,
            italian_data_dir=italian_dir,
            output_dir=output_dir,
            target_count=500,
            batch_size=2,
            device_spec="cpu",
            dtype_spec="fp32",
        )

    assert existing_result.read_text(
        encoding="utf-8"
    ) == "previous-success"
