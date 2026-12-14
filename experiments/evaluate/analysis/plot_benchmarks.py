import argparse
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_benchmarks(csv_path, output_dir):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("No benchmark results found.")

    grouped = {}

    for row in rows:
        language = row["language"]
        metric = row["metric"]
        task = row["task"]
        experiment = row["experiment_id"]
        position = row.get("cpt_tokens_total")
        if position not in (None, ""):
            experiment = f"{experiment} @ {int(position) / 1_000_000:g}M"
        elif row.get("checkpoint_sha256"):
            experiment = f"{experiment} [{row['checkpoint_sha256'][:8]}]"

        if language not in {"en", "it"}:
            raise ValueError(f"Unknown language: {language}")

        if metric not in {"acc", "acc_norm"}:
            continue

        value = float(row["value"])

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid benchmark accuracy.")

        stderr_raw = row.get("stderr", "")

        if stderr_raw in ("", None):
            stderr = None
        else:
            try:
                stderr = float(stderr_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid benchmark stderr.") from exc

            if not math.isfinite(stderr) or stderr < 0:
                raise ValueError("Invalid benchmark stderr.")

        evaluation_kind = row["evaluation_kind"]
        if evaluation_kind not in {
            "scientific_full",
            "exploratory",
            "smoke",
        }:
            raise ValueError(
                f"Unknown evaluation kind: {evaluation_kind}"
            )
        key = (evaluation_kind, language, metric, task)
        grouped.setdefault(key, []).append(
            (experiment, value, stderr)
        )

    if not grouped:
        raise ValueError("No accuracy metrics found.")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}

    for (evaluation_kind, language, metric, task), values in grouped.items():
        labels = [experiment for experiment, _, _ in values]
        accuracies = [value for _, value, _ in values]
        errors = [stderr for _, _, stderr in values]
        fig, ax = plt.subplots(figsize=(8, 5))
        if all(error is not None for error in errors):
            ax.bar(
                labels,
                accuracies,
                yerr=errors,
                capsize=5,
            )
        else:
            ax.bar(labels, accuracies)
            ax.text(
                0.5,
                0.95,
                "Error bars unavailable or incomplete",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9,
            )

        ax.set_title(f"{evaluation_kind} — {language.upper()} — {task} — {metric}")
        ax.set_xlabel("Experiment")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)

        fig.tight_layout()

        kind_dir = output_dir / evaluation_kind
        kind_dir.mkdir(parents=True, exist_ok=True)

        output_path = kind_dir / f"{language}_{task}_{metric}.png"
        fig.savefig(output_path, dpi=160)
        plt.close(fig)

        outputs[f"{evaluation_kind}/{language}/{task}/{metric}"] = output_path

    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Plot Track F benchmark comparisons"
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    outputs = plot_benchmarks(args.csv, args.output)
    print(f"Generated {len(outputs)} plots")

    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
