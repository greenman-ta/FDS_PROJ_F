import argparse
import csv
import json
import math
import hashlib
from pathlib import Path

FIELDS = [
    "run_role",
    "segment_id",
    "experiment_id",
    "training_run_id",
    "language",
    "split",
    "cpt_tokens_total",
    "cpt_tokens_it",
    "cpt_tokens_en",
    "loss",
    "perplexity",
    "evaluated_targets",
    "protocol_id",
    "data_sha256",
    "dtype",
    "backend",
    "base_checkpoint_sha256",
    "checkpoint_sha256",
    "source",
]

def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))

def positive_integer(value):
    return type(value) is int and value > 0

def collect_training_curves(summary_path, training_dirs, output_csv):
    summary = read_json(summary_path)

    if "baseline" not in summary:
        raise ValueError("Missing original-model baseline.")

    baseline = summary["baseline"]

    if baseline.get("evaluation_kind") != "scientific_full":
        raise ValueError("Baseline must be scientific_full.")

    protocol_id = baseline["protocol_id"]
    baseline_hash = baseline["checkpoint_sha256"]

    trajectories = {}
    rows = []
    for language in ("it", "en"):
        report = baseline[language]

        if report["coverage"] != "full":
            raise ValueError("Baseline has partial loss coverage.")

        rows.append({
            "run_role": "baseline",
            "segment_id": 0,
            "experiment_id": baseline.get("experiment_id", "baseline"),
            "training_run_id": baseline["run_id"],
            "language": language,
            "split": report["split"],
            "cpt_tokens_total": 0,
            "cpt_tokens_it": 0,
            "cpt_tokens_en": 0,
            "loss": report["loss"],
            "perplexity": report["perplexity"],
            "evaluated_targets": report["evaluated_targets"],
            "protocol_id": protocol_id,
            "data_sha256": report["data_sha256"],
            "dtype": report.get("dtype", ""),
            "backend": report.get("loss_backend", ""),
            "base_checkpoint_sha256": baseline_hash,
            "checkpoint_sha256": baseline_hash,
            "source": baseline["source_evaluation"],
        })

    for run_role, directory in training_dirs.items():
        if run_role not in {"run_a", "run_b"}:
            raise ValueError(f"Unknown CPT role: {run_role}")

        run_dir = Path(directory)
        config = read_json(run_dir / "resolved_config.json")
        log_path = run_dir / "training.jsonl"

        experiment_id = config["experiment_id"]
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("Missing experiment identity")
        if config.get("include_english") is not (run_role == "run_b"):
            raise ValueError("Training mixture does not match A/B role")
        interval = config["monitoring_interval"]
        budget = config["final_budget"]
        warmup = config["warmup_targets"]
        cooldown = config["cooldown_targets"]
        if (not positive_integer(interval) or not positive_integer(budget)
                or any(type(v) is not int or v < 0 for v in (warmup, cooldown))
                or warmup + cooldown > budget):
            raise ValueError("Invalid monitoring/schedule configuration")
        peaks = {key: config["optimizer"][key] for key in ("lr", "muon_lr")}
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in peaks.values()):
            raise ValueError("Invalid configured peak learning rates")
        expected = list(range(interval, budget, interval)) + [budget]
        observed_thresholds = set()
        segment_id = 0
        last_index = -1
        reached = 0

        if config["base_checkpoint_sha256"] != baseline_hash:
            raise ValueError("CPT run uses a different base checkpoint.")

        run_id = run_dir.name
        seen_positions = set()
        last_position = 0

        with log_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                event = json.loads(line)

                if event.get("run_id") != run_id:
                    raise ValueError(
                        f"Run identity mismatch at {log_path}:{line_number}"
                    )

                if event.get("event") == "train":
                    reached_total = event["consumed_tokens"]["total"]
                    if type(reached_total) is not int or not 0 <= reached_total <= budget:
                        raise ValueError("Invalid training progress")
                    reached = max(reached, reached_total)
                if event.get("event") != "validation":
                    continue

                counts = event["consumed_tokens"]
                total = counts["total"]
                italian = counts["it"]
                english = counts["en"]

                if (
                    not positive_integer(total)
                    or type(italian) is not int
                    or type(english) is not int
                    or italian < 0
                    or english < 0
                    or italian + english != total
                    or total > config["final_budget"]
                ):
                    raise ValueError("Invalid actual CPT token counts.")

                if total in seen_positions:
                    raise ValueError(
                        f"Duplicate validation at {total} CPT tokens."
                    )

                if total <= last_position:
                    raise ValueError("Non-increasing validation positions.")

                reached = max(reached, total)
                # Match a threshold to its observed position; retain actual x values.
                candidates = [i for i, threshold in enumerate(expected) if threshold <= total]
                if not candidates:
                    raise ValueError("Validation precedes the first monitoring threshold")
                index = candidates[-1]
                if expected[index] in observed_thresholds:
                    raise ValueError("Multiple validations for one monitoring threshold")
                if index > last_index + 1:
                    segment_id += 1
                last_index = index
                observed_thresholds.add(expected[index])
                seen_positions.add(total)
                last_position = total

                for language in ("it", "en"):
                    measurement = event[language]
                    reference = baseline[language]

                    for key in ("language", "split", "data_sha256"):
                        if measurement.get(key) != (
                            language if key == "language"
                            else reference[key]
                        ):
                            raise ValueError(
                                f"Incompatible {language} {key}."
                            )

                    if measurement.get("protocol_id") != protocol_id:
                        raise ValueError("Monitoring protocol mismatch.")

                    targets = measurement.get("evaluated_targets")
                    if (
                        not positive_integer(targets)
                        or targets != reference["evaluated_targets"]
                    ):
                        raise ValueError(
                            f"Incompatible {language} monitoring coverage."
                        )

                    if measurement.get("full_vocabulary") is not True:
                        raise ValueError("Monitoring is not full-vocabulary.")

                    loss = measurement.get("loss")
                    ppl = measurement.get("perplexity")

                    if (
                        type(loss) not in (int, float)
                        or type(ppl) not in (int, float)
                        or not math.isfinite(loss)
                        or not math.isfinite(ppl)
                        or ppl <= 0
                    ):
                        raise ValueError("Invalid monitoring CE/PPL.")

                    if measurement.get("dtype") != reference.get("dtype"):
                        raise ValueError("Monitoring dtype mismatch.")

                    if measurement.get("backend") != reference.get(
                        "loss_backend"
                    ):
                        raise ValueError("Monitoring backend mismatch.")

                    rows.append({
                        "run_role": run_role,
                        "segment_id": segment_id,
                        "experiment_id": experiment_id,
                        "training_run_id": run_id,
                        "language": language,
                        "split": measurement["split"],
                        "cpt_tokens_total": total,
                        "cpt_tokens_it": italian,
                        "cpt_tokens_en": english,
                        "loss": loss,
                        "perplexity": ppl,
                        "evaluated_targets": targets,
                        "protocol_id": protocol_id,
                        "data_sha256": measurement["data_sha256"],
                        "dtype": measurement["dtype"],
                        "backend": measurement["backend"],
                        "base_checkpoint_sha256": baseline_hash,
                        # Monitoring is performed on the in-memory model.
                        "checkpoint_sha256": "",
                        "source": f"{log_path}:{line_number}",
                    })

        missing = [target for target in expected if target <= reached and target not in observed_thresholds]
        trajectories[run_role] = {
            "experiment_id": experiment_id, "training_run_id": run_id,
            "observed_through": last_position, "training_reached": reached,
            "final_budget": budget, "monitoring_interval": interval,
            "warmup_targets": warmup, "cooldown_targets": cooldown,
            "optimizer": peaks, "missing_monitoring_targets": missing,
            "status": ("no_monitoring" if not seen_positions else
                       "missing_monitoring" if missing else
                       "complete_observations" if last_position == budget else "partial"),
        }

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_csv.with_suffix(
        output_csv.suffix + ".tmp"
    )

    with temporary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(output_csv)
    metadata = {"schema_version": 1,
                "csv_sha256": hashlib.sha256(output_csv.read_bytes()).hexdigest(),
                "trajectories": trajectories}
    metadata_path = output_csv.with_suffix(".metadata.json")
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    return rows

def main():
    parser = argparse.ArgumentParser(
        description="Collect offline CPT validation curves."
    )
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    collect_training_curves(
        args.summary,
        {"run_a": args.run_a, "run_b": args.run_b},
        args.output,
    )

if __name__ == "__main__":
    main()
