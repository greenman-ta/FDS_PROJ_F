import argparse
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {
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

    grouped = {}

    for record in records:
        experiment = record["experiment_id"]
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

                if not points:
                    continue

                ax.plot(
                    [point["tokens"] / 1_000_000 for point in points],
                    [point[metric] for point in points],
                    marker="o",
                    label=display,
                )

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
