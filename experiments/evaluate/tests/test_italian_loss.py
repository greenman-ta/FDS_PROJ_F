
"""CPU tests for configurable Italian validation coverage."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.evaluate import italian_loss


class TinyModel(torch.nn.Module):
    """Minimal model with a predictable mean loss."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.cfg = SimpleNamespace(
            vocab_size=32768,
            max_seq_len=2048,
        )
        self.seen_grad_states = []

    def forward(self, x, y):
        self.seen_grad_states.append(torch.is_grad_enabled())
        return y.float().mean() / 1000 + self.dummy * 0


@pytest.fixture
def prepared_data(tmp_path, monkeypatch):
    """Create a small synthetic validation stream."""
    data_dir = tmp_path / "italian"
    data_dir.mkdir()

    # Token values: 0, 1, 2, ..., 2051
    tokens = np.arange(2052, dtype=np.uint16)
    path = data_dir / "val_it.bin"
    tokens.tofile(path)

    monkeypatch.setattr(
        italian_loss,
        "italian_validation_files",
        lambda directory: (path, "synthetic-sha256"),
    )
    monkeypatch.setattr(
        italian_loss,
        "load_metadata",
        lambda directory: {
            "files": {"val_it.bin": len(tokens)}
        },
    )
    return data_dir


def test_partial_sequence(prepared_data):
    model = TinyModel()
    model.train()

    result = italian_loss.evaluate_italian_loss(
        model,
        prepared_data,
        target_count=5,
        dtype=torch.float32,
    )

    # Targets 1, 2, 3, 4, 5
    assert result["loss"] == pytest.approx(0.003)
    assert result["evaluated_targets"] == 5
    assert model.training
    assert not any(model.seen_grad_states)


def test_full_and_partial_sequences(prepared_data):
    model = TinyModel()

    result = italian_loss.evaluate_italian_loss(
        model,
        prepared_data,
        batch_size=4,
        target_count=2051,
        dtype=torch.float32,
    )

    # Mean of all targets from 1 to 2051
    expected = (1 + 2051) / 2 / 1000

    assert result["loss"] == pytest.approx(expected)
    assert result["evaluated_targets"] == 2051
    assert result["sequences"] == 2


def test_rejects_unavailable_targets(prepared_data):
    model = TinyModel()

    with pytest.raises(ValueError, match="only 2051"):
        italian_loss.evaluate_italian_loss(
            model,
            prepared_data,
            target_count=2052,
            dtype=torch.float32,
        )


def test_real_miniple_partial_sequence(prepared_data):
    """Compare Italian scoring against the actual MiniPLE forward pass."""
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(42)

    cfg = MiniPLEConfig(
        n_layers=1,
        d_model=64,
        d_ff=128,
        n_heads=1,
        n_kv_heads=1,
        head_dim=64,
        attention_pattern="G",
        ple_dim=16,
        local_window=32,
        loss_backend="chunked",
        ce_chunk_size=128,
    )

    model = MiniPLE(cfg)
    model.train()

    # Seven targets
    tokens = torch.arange(8, dtype=torch.long)
    x = tokens[:-1].unsqueeze(0)
    y = tokens[1:].unsqueeze(0)

    #calculate loss directly using MiniPLE
    model.eval()
    with torch.no_grad():
        expected = float(model(x, y))

    model.train()

    result = italian_loss.evaluate_italian_loss(
        model,
        prepared_data,
        batch_size=1,
        dtype=torch.float32,
        target_count=7,
    )

    assert result["loss"] == pytest.approx(
        expected, rel=1e-5, abs=1e-5
    )
    assert result["evaluated_targets"] == 7
    assert model.training


def test_real_miniple_full_and_partial(prepared_data):
    """Compare weighted full+partial scoring against MiniPLE directly."""
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(42)

    cfg = MiniPLEConfig(
        n_layers=1,
        d_model=64,
        d_ff=128,
        n_heads=1,
        n_kv_heads=1,
        head_dim=64,
        attention_pattern="G",
        ple_dim=16,
        local_window=32,
        loss_backend="chunked",
        ce_chunk_size=128,
    )

    model = MiniPLE(cfg)
    model.eval()

    tokens = torch.arange(2052, dtype=torch.long)

    with torch.no_grad():
        full_loss = float(
            model(tokens[:2048][None, :], tokens[1:2049][None, :])
        )
        partial_loss = float(
            model(tokens[2048:2051][None, :],
                  tokens[2049:2052][None, :])
        )

    expected = (full_loss * 2048 + partial_loss * 3) / 2051

    result = italian_loss.evaluate_italian_loss(
        model,
        prepared_data,
        batch_size=1,
        dtype=torch.float32,
        target_count=2051,
    )

    assert result["loss"] == pytest.approx(
        expected, rel=1e-5, abs=1e-5
    )
    assert result["evaluated_targets"] == 2051
    assert result["sequences"] == 2
    assert not model.training
