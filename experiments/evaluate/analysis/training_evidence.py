"""Offline training objectives, replay accounting, and segment hardware evidence."""

import csv
import json
from pathlib import Path


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    records = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # Abrupt termination may truncate only the final append.
            records.append({"event": "truncated_log_tail", "source": str(path)})
    return records


def training_evidence(directory, *, only_segments=None):
    directory = Path(directory)
    events = jsonl(directory / "execution.jsonl")
    starts = {event["segment_id"]: event for event in events if event["event"] == "segment_start"}
    ends = {event["segment_id"]: event for event in events if event["event"] == "segment_end"}
    if only_segments is not None:
        starts = {key: value for key, value in starts.items() if key in only_segments}
    positions = {key: value["start_targets"] for key, value in starts.items()}
    rows, replay_targets, replay_updates = [], 0, 0
    peaks = {"peak_allocated_gib": [], "peak_reserved_gib": []}
    for event in events + jsonl(directory / "training.jsonl"):
        segment = event.get("segment_id")
        if segment not in starts:
            continue
        for key in peaks:
            setup = event.get("setup_peaks", {}).get(key)
            if setup is not None:
                peaks[key].append(setup)
            if event.get(key) is not None:
                peaks[key].append(event[key])
        if event["event"] not in ("train", "train_replay"):
            continue
        total = event["consumed_tokens"]["total"]
        delta = total - positions[segment]
        if delta <= 0:
            raise ValueError("Training exposures must advance within a segment")
        positions[segment] = total
        if event["event"] == "train_replay":
            replay_targets += delta
            replay_updates += 1
        rows.append({"segment_id": segment, "event": event["event"],
                     "cpt_tokens_total": total, "update_targets": delta,
                     "loss": event["loss"], "elapsed_seconds": event["elapsed_seconds"],
                     "adamw_lr": event.get("lr_by_group", {}).get("adamw"),
                     "muon_lr": event.get("lr_by_group", {}).get("muon")})
    closed = [ends[key] for key in starts if key in ends]
    return {
        "consumed_targets": max(positions.values(), default=0),
        "replayed_targets": replay_targets, "replayed_updates": replay_updates,
        "segments": len(starts), "open_segments": sorted(set(starts) - set(ends)),
        "recorded_loop_seconds": sum(event["elapsed_seconds"] for event in closed),
        **{key: max(values) if values else None for key, values in peaks.items()},
        "environment": [event.get("environment") for event in starts.values()],
        "segment_records": events, "rows": rows,
    }


def export_training_objectives(training_dirs, output_dir):
    """Keep training loss separate from held-out CE and skip replay in the plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, evidence = [], {}
    fig, axis = plt.subplots(figsize=(9, 5))
    for role, directory in training_dirs.items():
        config = json.loads((Path(directory) / "resolved_config.json").read_text())
        measured = training_evidence(directory)
        evidence[role] = measured
        color = "tab:blue" if role == "run_a" else "tab:orange"
        for row in measured["rows"]:
            all_rows.append({"run_role": role, "experiment_id": config["experiment_id"],
                             "objective": config["training_objective"], **row})
        segments = list(dict.fromkeys(row["segment_id"] for row in measured["rows"]))
        labelled = False
        for segment in segments:
            rows = [r for r in measured["rows"] if r["segment_id"] == segment and r["event"] == "train"]
            if rows:
                axis.plot([r["cpt_tokens_total"] / 1e6 for r in rows], [r["loss"] for r in rows],
                          color=color, label=f"{role}: {config['training_objective']}" if not labelled else None)
                labelled = True
        if config["warmup_targets"]:
            axis.axvline(config["warmup_targets"] / 1e6, color=color, linestyle=":")
        if config["cooldown_targets"]:
            axis.axvline((config["final_budget"] - config["cooldown_targets"]) / 1e6,
                         color=color, linestyle="--")
    if not all_rows:
        raise ValueError("No training objectives recorded")
    csv_path = output_dir / "training_objectives.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    axis.set(xlabel="Additional CPT targets (millions)", ylabel="Training objective (nats)")
    axis.legend(); axis.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output_dir / "training_objectives.png", dpi=160); plt.close(fig)
    (output_dir / "training_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence
