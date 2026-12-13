import copy
import json
import copy
import pytest

from experiments.evaluate.protocol import (
    load_protocol,
    validate_protocol,
)


def test_load_default_protocol():
    """The project protocol must load successfully."""
    protocol = load_protocol()

    assert protocol["protocol_id"] == "track-f-evaluation-v3-faq"
    assert protocol["english_frozen_targets"] == 262144
    assert protocol["it_dev_targets"] == "all"
    assert protocol["ce_batch_size"] == 4


def test_rejects_missing_field():
    """A missing mandatory field must be rejected."""
    protocol = copy.deepcopy(load_protocol())
    del protocol["protocol_id"]

    with pytest.raises(ValueError, match="Missing protocol fields"):
        validate_protocol(protocol)


def test_rejects_wrong_english_coverage():
    """English frozen coverage must not change."""
    protocol = copy.deepcopy(load_protocol())
    protocol["english_frozen_targets"] = 100000

    with pytest.raises(ValueError, match="English frozen coverage"):
        validate_protocol(protocol)


def test_rejects_invalid_italian_coverage():
    """Italian coverage must be 'all' or a positive integer."""
    protocol = copy.deepcopy(load_protocol())
    protocol["it_dev_targets"] = -1

    with pytest.raises(ValueError, match="it_dev_targets"):
        validate_protocol(protocol)


@pytest.mark.parametrize(
    "field,invalid_value",
    [
        ("it_dev_full_targets", 1_000_000),
        ("it_test_targets", 2_000_000),
        ("it_dev_full_targets", True),
        ("it_test_targets", "all"),
    ],
)
def test_rejects_invalid_full_coverage(field, invalid_value):
    """Scientific full coverage must match the Track F protocol."""
    protocol = copy.deepcopy(load_protocol())
    protocol[field] = invalid_value

    with pytest.raises(ValueError, match=field):
        validate_protocol(protocol)


def test_load_protocol_from_custom_file(tmp_path):
    """The loader must support an explicitly provided JSON path."""
    protocol = copy.deepcopy(load_protocol())
    protocol["protocol_id"] = "track-f-test-custom"

    path = tmp_path / "custom_protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")

    loaded = load_protocol(path)

    assert loaded["protocol_id"] == "track-f-test-custom"
    assert loaded["english_frozen_targets"] == 262144

@pytest.mark.parametrize(
    "field,invalid_value",
    [
        ("benchmark_batch_size", 4),
        ("benchmark_batch_size", True),
        ("benchmark_num_fewshot", 5),
        ("benchmark_limit", 100),
        ("benchmark_seeds", {
            "random_seed": 42,
            "numpy_random_seed": 1234,
            "torch_random_seed": 1234,
            "fewshot_random_seed": 1234,
        }),
    ],
)
def test_rejects_invalid_benchmark_settings(field, invalid_value):
    """Reject configurations incompatible with full zero-shot evaluation."""

    protocol = copy.deepcopy(load_protocol())
    protocol[field] = invalid_value

    with pytest.raises(ValueError, match=field):
        validate_protocol(protocol)

@pytest.mark.parametrize("language", ["en", "it"])
def test_rejects_missing_benchmark_task(language):
    """Reject an incomplete benchmark suite."""

    protocol = copy.deepcopy(load_protocol())
    protocol["benchmark_tasks"][language].pop()

    with pytest.raises(ValueError, match="benchmark_tasks"):
        validate_protocol(protocol)

def test_rejects_non_exploratory_study_design():
    from experiments.evaluate.protocol import (
        load_protocol,
        validate_protocol,
    )
    protocol = copy.deepcopy(load_protocol())
    protocol["study_design"] = "confirmatory"
    with pytest.raises(ValueError, match="study_design"):
        validate_protocol(protocol)

@pytest.mark.parametrize(
    "field,invalid_value",
    [
        ("monitor_every_tokens", 10_000_000),
        ("checkpoint_every_tokens", 100_000_000),
    ],
)
def test_rejects_wrong_training_cadence(field, invalid_value):
    from experiments.evaluate.protocol import (
        load_protocol,
        validate_protocol,
    )
    protocol = copy.deepcopy(load_protocol())
    protocol[field] = invalid_value

    with pytest.raises(ValueError, match=field):
        validate_protocol(protocol)
