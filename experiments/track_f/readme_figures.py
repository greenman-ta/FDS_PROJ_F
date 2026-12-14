"""Per-run loss figures for the repository README, drawn from the saved Track F curves.

Reads the monitoring table packaged with Run C, which holds the original model and Runs A, B
and C, and writes one figure per run to results/track_f/figures/: Italian dev CE and English
CE against CPT targets, with the original model as a reference line. Both panels use the same
axis range for every run, so the figures can be compared side by side. Nothing else changes.

    python -m experiments.track_f.readme_figures
"""

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CURVES = REPO / "results/track_f/extra/run_c_lora/tables/training_curves.csv"
OUTPUT = REPO / "results/track_f/figures"
# Same colours as the combined A/B/C plots in results/track_f/extra/run_c_lora/plots/.
RUNS = {"run_a": ("Run A: 100% Italian", "C0"),
        "run_b": ("Run B: 75% Italian / 25% English", "C1"),
        "run_c": ("Run C: LoRA, Run B's data", "C2")}
PANELS = (("it", "dev", "Italian dev CE"), ("en", "frozen", "English CE (frozen L2)"))


def load_curves(path=CURVES):
    """{(language, run_role): [(cpt_targets, loss), ...]} for the monitored splits."""
    curves = {}
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for language, split, _ in PANELS:
                if row["language"] == language and row["split"] == split:
                    curves.setdefault((language, row["run_role"]), []).append(
                        (int(row["cpt_tokens_total"]), float(row["loss"])))
    for language, _, _ in PANELS:
        if len(curves.get((language, "baseline"), [])) != 1:
            raise ValueError(f"Expected one original-model {language} measurement")
        for role in RUNS:
            if not curves.get((language, role)):
                raise ValueError(f"No {language} curve for {role}")
    return {key: sorted(points) for key, points in curves.items()}


def plot_run(curves, role, path, limits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    label, colour = RUNS[role]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (language, _, title) in zip(axes, PANELS):
        points = curves[(language, role)]
        ax.plot([p[0] / 1e6 for p in points], [p[1] for p in points], marker="o", markersize=3,
                color=colour, label=label)
        ax.axhline(curves[(language, "baseline")][0][1], color="black", linewidth=1, label="original model")
        ax.set(title=title, xlabel="CPT targets (M)", ylabel="CE (nats)", ylim=limits[language])
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle(label); fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--curves", type=Path, default=CURVES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    curves = load_curves(args.curves)
    limits = {}
    for language, _, _ in PANELS:
        values = [loss for (lang, _), points in curves.items() if lang == language for _, loss in points]
        margin = 0.05 * (max(values) - min(values))
        limits[language] = (min(values) - margin, max(values) + margin)
    args.output.mkdir(parents=True, exist_ok=True)
    for role in RUNS:
        print(plot_run(curves, role, args.output / f"{role}_loss.png", limits))


if __name__ == "__main__":
    main()
