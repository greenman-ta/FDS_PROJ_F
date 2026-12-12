from types import SimpleNamespace
import pytest
import torch
from experiments.evaluate import monitoring

class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.child = torch.nn.Linear(1, 1)
        self.cfg = SimpleNamespace(loss_backend="chunked")

@pytest.fixture
def fake_data(monkeypatch, tmp_path):
    """Replace real dataset validation and scoring with controlled values."""
    en_dir = tmp_path / "english"
    it_dir = tmp_path / "italian"
    en_dir.mkdir()
    it_dir.mkdir()
    monkeypatch.setattr(
        monitoring,
        "load_metadata",
        lambda path: {"files": {"val_it.bin": 2052}},
    )

    calls = []

    monkeypatch.setattr(
        monitoring,
        "validation_files",
        lambda path: (en_dir / "val_l2.bin", "english-sha"),
    )

    def fake_cached_validation_files(data_dir, validator, validation_filename):
        if validation_filename == "val_l2.bin":
            return en_dir / "val_l2.bin", "english-sha"
        if validation_filename == "val_it.bin":
            return it_dir / "val_it.bin", "italian-sha"
        raise ValueError(f"Unexpected validation file: {validation_filename}")

    monkeypatch.setattr(
        monitoring,
        "cached_validation_files",
        fake_cached_validation_files,
    )

    class FakeLoader:
        def __init__(self, **kwargs):
            calls.append(("loader", kwargs))

    monkeypatch.setattr(monitoring, "MemmapTokenLoader", FakeLoader)

    def fake_english_evaluate(*, model, loader, sequences, device, dtype):
        calls.append(("english", model, sequences))
        assert not model.training
        assert not torch.is_grad_enabled()
        torch.rand(3)
        return 2.0

    def fake_italian_evaluate(
        model, data_dir, batch_size, dtype, target_count, validated_files
    ):
        calls.append(("italian", model, target_count))
        assert not model.training
        assert not torch.is_grad_enabled()
        torch.rand(3)

        return {
            "loss": 1.5,
            "perplexity": torch.exp(torch.tensor(1.5)).item(),
            "evaluated_targets": 123,
            "validation_sha256": "italian-sha",
        }

    monkeypatch.setattr(
        monitoring, "evaluate", fake_english_evaluate
    )
    monkeypatch.setattr(
        monitoring, "evaluate_italian_loss", fake_italian_evaluate
    )

    return en_dir, it_dir, calls


def test_monitoring_preserves_training_state(fake_data):
    en_dir, it_dir, calls = fake_data
    model = TinyModel()
    model.train()

    #start with mixed modes to test restoration of individual modules
    model.child.eval()

    initial_modes = {
        module: module.training for module in model.modules()
    }
    initial_weights = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    torch.manual_seed(12345)
    initial_rng = torch.random.get_rng_state().clone()

    result = monitoring.evaluate_training_losses(
        model,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        protocol={
            "protocol_id": "test-v1",
            "ce_batch_size": 2,
            "ce_dtype": "float32",
            "it_dev_targets": 123,
        },
    )

    assert result["en"]["loss"] == pytest.approx(2.0)
    assert result["it"]["loss"] == pytest.approx(1.5)
    assert result["en"]["evaluated_targets"] == 128 * 2048
    assert result["it"]["evaluated_targets"] == 123

    assert result["en"]["split"] == "frozen"
    assert result["it"]["split"] == "dev"
    assert result["en"]["data_sha256"] == "english-sha"
    assert result["it"]["data_sha256"] == "italian-sha"
    assert result["en"]["protocol_id"] == "test-v1"

    assert [entry[0] for entry in calls] == [
        "loader", "english", "italian"
    ]
    assert calls[1][1] is model
    assert calls[2][1] is model

    for module, initial_mode in initial_modes.items():
        assert module.training == initial_mode

    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), initial_weights[name])

    assert torch.equal(torch.random.get_rng_state(), initial_rng)


def test_monitoring_restores_state_on_error(fake_data, monkeypatch):
    en_dir, it_dir, _ = fake_data
    model = TinyModel()
    model.train()
    model.child.eval()

    initial_modes = {
        module: module.training for module in model.modules()
    }

    torch.manual_seed(777)
    initial_rng = torch.random.get_rng_state().clone()

    def failing_evaluate(**kwargs):
        torch.rand(5)
        raise RuntimeError("Simulated evaluation failure")

    monkeypatch.setattr(monitoring, "evaluate", failing_evaluate)

    with pytest.raises(RuntimeError, match="Simulated"):
        monitoring.evaluate_training_losses(
            model,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            protocol={
                "protocol_id": "test-v1",
                "ce_batch_size": 2,
                "ce_dtype": "float32",
            },
        )

    for module, initial_mode in initial_modes.items():
        assert module.training == initial_mode

    assert torch.equal(torch.random.get_rng_state(), initial_rng)


def test_monitoring_rejects_invalid_protocol(fake_data):
    en_dir, it_dir, _ = fake_data
    model = TinyModel()

    with pytest.raises(ValueError, match="ce_batch_size"):
        monitoring.evaluate_training_losses(
            model,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            protocol={
                "protocol_id": "test-v1",
                "ce_batch_size": 0,
            },
        )

def test_monitoring_with_project_protocol(fake_data):
    """The real project protocol must work with the monitoring API."""
    from experiments.evaluate.protocol import load_protocol

    en_dir, it_dir, calls = fake_data
    model = TinyModel()

    protocol = load_protocol()

    result = monitoring.evaluate_training_losses(
        model,
        english_data_dir=en_dir,
        italian_data_dir=it_dir,
        protocol=protocol,
    )

    assert result["en"]["protocol_id"] == protocol["protocol_id"]
    assert result["it"]["protocol_id"] == protocol["protocol_id"]

    assert result["en"]["evaluated_targets"] == 262144
    assert result["en"]["split"] == "frozen"
    assert result["it"]["split"] == "dev"

    assert [entry[0] for entry in calls] == [
        "loader",
        "english",
        "italian",
    ]

def test_monitoring_rejects_invalid_full_protocol(fake_data):
    from experiments.evaluate.protocol import load_protocol

    en_dir, it_dir, _ = fake_data
    model = TinyModel()

    protocol = load_protocol()
    protocol["english_frozen_targets"] = 100000

    with pytest.raises(ValueError, match="English frozen coverage"):
        monitoring.evaluate_training_losses(
            model,
            english_data_dir=en_dir,
            italian_data_dir=it_dir,
            protocol=protocol,
        )