import argparse
import csv
import math
import json
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {
    "run_role", "segment_id",
    "experiment_id",
    "training_run_id",
    "language",
    "split",
    "cpt_tokens_total",
    "loss",
    "perplexity",
    "evaluated_targets",
    "protocol_id",
    "data_sha256",
}

def load_curve_metadata(csv_path):
    """Read the coverage/schedule sidecar bound to this exact CSV."""
    csv_path = Path(csv_path)
    metadata = json.loads(csv_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1 or metadata.get("csv_sha256") != hashlib.sha256(csv_path.read_bytes()).hexdigest():
        raise ValueError("Training curves CSV/metadata mismatch; regenerate both")
    return metadata["trajectories"]


def format_curve_coverage(csv_path):
    """Describe observed coverage without asserting training completion."""
    lines = ["", "### Monitoring coverage and configured schedule", ""]
    trajectories = load_curve_metadata(csv_path)
    for role in ("run_a", "run_b"):
        item = trajectories.get(role)
        if item is None:
            lines.append(f"- {role}: no training directory supplied.")
            continue
        lines.append(
            f"- {role} ({item['experiment_id']}): {item['status']}; "
            f"observations through {item['observed_through']:,} / {item['final_budget']:,} CPT targets; "
            f"logged training reached {item['training_reached']:,}. "
            f"Missing due monitors: {item['missing_monitoring_targets'] or 'none'}. "
            f"Warmup ends at {item['warmup_targets']:,}; cooldown starts at "
            f"{item['final_budget'] - item['cooldown_targets']:,}. "
            f"Configured peaks: AdamW {item['optimizer']['lr']:g}, Muon {item['optimizer']['muon_lr']:g}."
        )
    return lines


def plot_training_curves(csv_path, output_dir):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Incomplete training curves CSV schema.")

        records = list(reader)

    if not records:
        raise ValueError("No monitoring records available.")

    trajectories = load_curve_metadata(csv_path)
    grouped = {}

    for record in records:
        experiment = record["run_role"]
        language = record["language"]

        if experiment not in {"baseline", "run_a", "run_b"}:
            raise ValueError("Unexpected experiment in monitoring curves.")

        if language not in {"it", "en"}:
            raise ValueError("Unexpected monitoring language.")

        expected_split = "dev" if language == "it" else "frozen"
        if record["split"] != expected_split:
            raise ValueError("Incompatible monitoring split.")

        tokens = int(record["cpt_tokens_total"])
        targets = int(record["evaluated_targets"])

        if tokens < 0 or targets < 1:
            raise ValueError("Invalid training tokens or evaluation coverage.")

        loss = float(record["loss"])
        perplexity = float(record["perplexity"])

        if (
            not math.isfinite(loss)
            or not math.isfinite(perplexity)
            or perplexity <= 0
        ):
            raise ValueError("Non-finite monitoring metric.")

        key = (language, experiment)
        grouped.setdefault(key, []).append({
            "segment_id": int(record["segment_id"]),
            "tokens": tokens,
            "loss": loss,
            "perplexity": perplexity,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    for language, split in (("it", "dev"), ("en", "frozen")):
        baseline = grouped.get((language, "baseline"), [])

        if len(baseline) != 1 or baseline[0]["tokens"] != 0:
            raise ValueError(
                f"Expected exactly one {language} baseline at zero CPT tokens."
            )

        for metric, label in (
            ("loss", "Cross-entropy"),
            ("perplexity", "Perplexity"),
        ):
            fig, ax = plt.subplots(figsize=(8, 5))

            ax.scatter(
                [0],
                [baseline[0][metric]],
                marker="o",
                s=85,
                label="Original baseline",
                zorder=5,
            )

            for experiment, display in (
                ("run_a", "Run A — 100% IT"),
                ("run_b", "Run B — 75% IT / 25% EN"),
            ):
                points = sorted(
                    grouped.get((language, experiment), []),
                    key=lambda point: point["tokens"],
                )

                info = trajectories.get(experiment)
                color = "tab:blue" if experiment == "run_a" else "tab:orange"
                if not points:
                    ax.plot([], [], color=color, label=f"{display}: no monitoring")
                    continue
                if info is None:
                    raise ValueError("Missing trajectory metadata")
                segments = sorted({point["segment_id"] for point in points})
                for number, segment in enumerate(segments):
                    subset = [p for p in points if p["segment_id"] == segment]
                    ax.plot(
                        [point["tokens"] / 1_000_000 for point in subset],
                        [point[metric] for point in subset], marker="o", color=color,
                        label=f"{display} ({info['status']})" if number == 0 else None,
                    )
                if info["warmup_targets"]:
                    ax.axvline(info["warmup_targets"] / 1_000_000, color=color,
                               linestyle=":", alpha=0.6, label=f"{experiment} warmup end")
                if info["cooldown_targets"]:
                    ax.axvline((info["final_budget"] - info["cooldown_targets"]) / 1_000_000,
                               color=color, linestyle="--", alpha=0.6,
                               label=f"{experiment} cooldown start")

            ax.set_xlabel("Additional CPT tokens consumed (millions)")
            ax.set_ylabel(label)
            ax.set_title(f"{language.upper()} {split} — {label}")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()

            destination = output_dir / f"{language}_{metric}_vs_cpt_tokens.png"
            fig.savefig(destination, dpi=160)
            plt.close(fig)
            outputs.append(destination)

    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Plot offline CPT CE/PPL learning curves."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    plot_training_curves(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
