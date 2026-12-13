"""Join saved evaluation results to immutable training registry entries."""

import json
from pathlib import Path

POSITION_FIELDS = [
    "training_experiment_id", "training_run_id", "cpt_tokens_total",
    "cpt_tokens_it", "cpt_tokens_en", "requested_milestone_tokens",
    "is_final", "position_source",
]


def checkpoint_position(report, training_dirs=(), *, baseline_hash=None):
    """Resolve by checkpoint hash, never by filename or legacy step geometry."""
    checkpoint_hash = report.get("checkpoint_sha256")
    matches = []
    for directory in training_dirs:
        directory = Path(directory)
        registry_path = directory / "checkpoints.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        config = json.loads((directory / "resolved_config.json").read_text(encoding="utf-8"))
        if registry.get("schema_version") != 1:
            raise ValueError("Unsupported checkpoint registry schema")
        if registry.get("experiment_id") != config["experiment_id"]:
            raise ValueError("Registry/config experiment identity mismatch")
        if not isinstance(registry.get("run_id"), str) or not registry["run_id"]:
            raise ValueError("Missing training run identity")
        if baseline_hash is not None and config["base_checkpoint_sha256"] != baseline_hash:
            raise ValueError("Registry uses a different original checkpoint")
        for entry in registry["checkpoints"]:
            if entry["sha256"] != checkpoint_hash:
                continue
            counts = entry["consumed_tokens"]
            if (any(type(counts.get(k)) is not int or counts[k] < 0 for k in ("total", "it", "en"))
                    or counts["total"] != counts["it"] + counts["en"]
                    or not 0 < counts["total"] <= config["final_budget"]):
                raise ValueError("Invalid registry CPT counts")
            milestone = entry["requested_milestone_tokens"]
            if type(milestone) is not int or not 0 < milestone <= counts["total"]:
                raise ValueError("Invalid requested milestone")
            if type(entry["is_final"]) is not bool:
                raise ValueError("Invalid final checkpoint marker")
            if entry["is_final"] != (counts["total"] == config["final_budget"]):
                raise ValueError("Final checkpoint disagrees with budget")
            metadata = report.get("cpt_metadata")
            if metadata is not None:
                expected = {"experiment_id": registry["experiment_id"],
                            "run_id": registry["run_id"], "consumed_tokens": counts,
                            "requested_milestone_tokens": milestone}
                if any(metadata.get(k) != v for k, v in expected.items()):
                    raise ValueError("Evaluation CPT metadata contradicts registry")
            matches.append({
                "training_experiment_id": registry["experiment_id"],
                "training_run_id": registry["run_id"],
                **{f"cpt_tokens_{k}": counts[k] for k in ("total", "it", "en")},
                "requested_milestone_tokens": milestone,
                "is_final": entry["is_final"],
                "position_source": str(registry_path.resolve()),
            })
    if len(matches) > 1:
        raise ValueError("Ambiguous checkpoint hash across registries")
    if checkpoint_hash == baseline_hash and baseline_hash is not None:
        if matches:
            raise ValueError("Original checkpoint also registered as CPT")
        return {"training_experiment_id": "", "training_run_id": "",
                "cpt_tokens_total": 0, "cpt_tokens_it": 0, "cpt_tokens_en": 0,
                "requested_milestone_tokens": None, "is_final": False,
                "position_source": "original_baseline"}
    if not matches:
        raise ValueError("Evaluated checkpoint hash is absent from training registries")
    return matches[0]
