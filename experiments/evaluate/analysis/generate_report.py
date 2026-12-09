import argparse
from pathlib import Path
from experiments.evaluate.analysis.compare_losses import compare_losses
from experiments.evaluate.analysis.plot_losses import plot_loss_comparison

def generate_loss_report(summary_path, output_dir):
    summary_path = Path(summary_path)
    output_dir = Path(output_dir)

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing summary file: {summary_path}"
        )

    csv_path = output_dir / "loss_comparison.csv"
    plots_dir = output_dir / "plots"
    rows = compare_losses(summary_path, csv_path)
    plots = plot_loss_comparison(csv_path, plots_dir)

    return {
        "csv": csv_path,
        "plots": plots,
        "checkpoint_count": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate Track F CE/PPL comparison report"
    )
    parser.add_argument(
        "--summary", required=True, type=Path
    )
    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()
    result = generate_loss_report(args.summary, args.output)

    print(f"Compared checkpoints: {result['checkpoint_count']}")
    print(f"CSV: {result['csv']}")

    for name, path in result["plots"].items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
