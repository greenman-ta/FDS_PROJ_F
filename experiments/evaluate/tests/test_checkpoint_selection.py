import pytest
from experiments.evaluate.checkpoint_selection import (
    select_best_checkpoint,
)

def test_selects_lowest_italian_dev_loss():
    records = [
        {"step_tokens": 150_000_000, "it_dev_loss": 4.85,
         "checkpoint": "ckpt_150m.pt"},
        {"step_tokens": 300_000_000, "it_dev_loss": 4.32,
         "checkpoint": "ckpt_300m.pt"},
        {"step_tokens": 450_000_000, "it_dev_loss": 4.11,
         "checkpoint": "ckpt_450m.pt"},
        {"step_tokens": 600_000_000, "it_dev_loss": 4.24,
         "checkpoint": "ckpt_600m.pt"},
    ]

    best = select_best_checkpoint(records)

    assert best["step_tokens"] == 450_000_000
    assert best["checkpoint"] == "ckpt_450m.pt"


def test_skips_monitoring_without_saved_weights():
    records = [
        {"step_tokens": 150_000_000, "it_dev_loss": 4.5,
         "checkpoint": "ckpt_150m.pt"},
        {"step_tokens": 160_000_000, "it_dev_loss": 4.0,
         "checkpoint": None},
        {"step_tokens": 300_000_000, "it_dev_loss": 4.3,
         "checkpoint": "ckpt_300m.pt"},
    ]

    best = select_best_checkpoint(records)

    assert best["checkpoint"] == "ckpt_300m.pt"


def test_tie_prefers_earlier_checkpoint():
    records = [
        {"step_tokens": 300_000_000, "it_dev_loss": 4.1,
         "checkpoint": "ckpt_300m.pt"},
        {"step_tokens": 150_000_000, "it_dev_loss": 4.1,
         "checkpoint": "ckpt_150m.pt"},
    ]

    best = select_best_checkpoint(records)

    assert best["checkpoint"] == "ckpt_150m.pt"


def test_rejects_missing_saved_checkpoints():
    records = [
        {"step_tokens": 10_000_000, "it_dev_loss": 4.0,
         "checkpoint": None},
    ]

    with pytest.raises(ValueError, match="No saved checkpoints"):
        select_best_checkpoint(records)


def test_rejects_nonfinite_loss():
    records = [
        {"step_tokens": 150_000_000, "it_dev_loss": float("nan"),
         "checkpoint": "ckpt_150m.pt"},
    ]

    with pytest.raises(ValueError, match="Invalid it_dev_loss"):
        select_best_checkpoint(records)
