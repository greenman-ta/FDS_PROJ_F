import csv
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_loss_comparison(csv_path, output_dir):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("No comparison results found")

    required = (
        "checkpoint",
        "it_ce",
        "en_ce",
        "it_ppl",
        "en_ppl",
    )

    for row in rows:
        if not all(key in row for key in required):
            raise ValueError("Missing comparison columns")

        for key in required[1:]:
            value = float(row[key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid value in {key}")

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = [row["checkpoint"] for row in rows]
    output_paths = {}

    metrics = {
        "it_ce": ("Italian dev Cross-Entropy", "Cross-Entropy"),
        "en_ce": ("English frozen Cross-Entropy", "Cross-Entropy"),
        "it_ppl": ("Italian dev Perplexity", "Perplexity"),
        "en_ppl": ("English frozen Perplexity", "Perplexity"),
    }

    for metric, (title, ylabel) in metrics.items():
        values = [float(row[metric]) for row in rows]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(checkpoints, values)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Checkpoint")
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(bottom=0)

        fig.tight_layout()

        output_path = output_dir / f"{metric}.png"
        fig.savefig(output_path, dpi=160)
        plt.close(fig)

        output_paths[metric] = output_path

    return output_paths
