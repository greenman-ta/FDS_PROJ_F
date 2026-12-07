import copy
import json

import pytest

from experiments.evaluate.protocol import (
    load_protocol,
    validate_protocol,
)


def test_load_default_protocol():
    """The project protocol must load successfully."""
    protocol = load_protocol()

    assert protocol["protocol_id"] == "track-f-evaluation-v1"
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


def test_rejects_invalid_checkpoint_selection():
    """Best checkpoint must be selected by minimum Italian dev loss."""
    protocol = copy.deepcopy(load_protocol())
    protocol["checkpoint_selection"]["metric"] = "english_loss"

    with pytest.raises(ValueError, match="it_dev_loss"):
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
