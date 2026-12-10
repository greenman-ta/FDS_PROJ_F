import argparse
from pathlib import Path
from experiments.evaluate.analysis.compare_losses import compare_losses
from experiments.evaluate.analysis.plot_losses import plot_loss_comparison
import csv
import math
import json
from experiments.evaluate.analysis.plot_benchmarks import plot_benchmarks

def format_benchmark_results(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("No benchmark results available.")

    required = {
        "experiment_id",
        "evaluation_kind",
        "language",
        "task",
        "metric",
        "value",
    }

    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Incomplete benchmark CSV schema.")

    grouped = {}

    for row in rows:
        kind = row["evaluation_kind"]
        language = row["language"]

        if kind not in {"scientific_full", "exploratory", "smoke"}:
            raise ValueError(f"Unknown evaluation kind: {kind}")

        if language not in {"en", "it"}:
            raise ValueError(f"Unknown language: {language}")

        metric = row["metric"]

        if metric not in {"acc", "acc_norm"}:
            raise ValueError(f"Unknown benchmark metric: {metric}")

        value = float(row["value"])

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid benchmark accuracy.")

        key = (kind, language)
        grouped.setdefault(key, []).append(row)

    lines = ["## Benchmark results", ""]

    for (kind, language), group in sorted(grouped.items()):
        lines.extend([
            f"### {language.upper()} — {kind}",
            "",
            "| Experiment | Task | Metric | Accuracy | Std. error |",
            "|---|---|---|---:|---:|",
        ])

        for row in group:
            stderr = row.get("stderr", "")

            if stderr in ("", None):
                formatted_stderr = "N/A"
            else:
                stderr_value = float(stderr)

                if (
                    not math.isfinite(stderr_value)
                    or stderr_value < 0
                ):
                    raise ValueError("Invalid benchmark stderr.")

                formatted_stderr = f"{stderr_value:.4f}"

            lines.append(
                f"| {row['experiment_id']} "
                f"| {row['task']} "
                f"| {row['metric']} "
                f"| {float(row['value']):.4f} "
                f"| {formatted_stderr} |"
            )

        lines.append("")

    return "\n".join(lines)

def format_tokenizer_results(json_path):
    json_path = Path(json_path)

    if not json_path.is_file():
        raise FileNotFoundError(json_path)

    with json_path.open(encoding="utf-8") as file:
        results = json.load(file)

    expected_languages = ("it_dev", "en_reference")

    if not isinstance(results, dict) or any(
        language not in results for language in expected_languages
    ):
        raise ValueError("Incomplete tokenizer statistics.")

    lines = [
        "## Tokenizer statistics",
        "",
        "Original fixed nanochat tokenizer (32,768 vocabulary entries).",
        "Italian dev and English frozen reference only.",
        "",
        "| Metric | IT dev | EN reference |",
        "|---|---:|---:|",
    ]

    metrics = [
        ("Documents", "documents"),
        ("Characters", "characters"),
        ("UTF-8 bytes", "utf8_bytes"),
        ("Text tokens", "tokens"),
        ("Tokens per character", "tokens_per_character"),
        ("Tokens per byte", "tokens_per_byte"),
        ("Characters per token", "characters_per_token"),
        ("Word fertility", "word_fertility"),
        ("Fraction over 2048 tokens", "fraction_documents_over_2048"),
        ("Round-trip failures", "roundtrip_failures"),
    ]

    def render(value):
        if value is None:
            return "N/A"
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Invalid tokenizer statistic.")
        if not math.isfinite(value):
            raise ValueError("Non-finite tokenizer statistic.")
        return str(value) if isinstance(value, int) else f"{value:.4f}"

    for label, key in metrics:
        values = []

        for language in expected_languages:
            stats = results[language]

            if not isinstance(stats, dict) or key not in stats:
                raise ValueError(
                    f"Missing tokenizer statistic: {language}/{key}"
                )

            values.append(render(stats[key]))

        lines.append(
            f"| {label} | {values[0]} | {values[1]} |"
        )

    lines.extend(["", "### Document length distribution", ""])
    lines.extend([
        "| Statistic | IT dev | EN reference |",
        "|---|---:|---:|",
    ])

    for key in ("mean", "median", "p90", "p99", "max"):
        values = []

        for language in expected_languages:
            distribution = results[language].get(
                "document_length_tokens", {}
            )

            if key not in distribution:
                raise ValueError(
                    f"Missing document length statistic: {language}/{key}"
                )

            values.append(render(distribution[key]))

        lines.append(f"| {key} | {values[0]} | {values[1]} |")

    lines.extend([
        "",
        "Word fertility uses whitespace-delimited words tokenized "
        "individually without special tokens.",
        "The byte-fallback share is not applicable to the original "
        "ByteLevel BPE tokenizer because explicit byte fallback is disabled.",
        "",
    ])

    return "\n".join(lines)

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


def generate_track_f_report(
    summary_path,
    benchmark_csv,
    tokenizer_json,
    output_dir,
):

    output_dir = Path(output_dir)
    benchmark_csv = Path(benchmark_csv)
    tokenizer_json = Path(tokenizer_json)

    benchmark_section = format_benchmark_results(benchmark_csv)
    tokenizer_section = format_tokenizer_results(tokenizer_json)

    loss_outputs = generate_loss_report(
        summary_path,
        output_dir,
    )

    benchmark_plots = plot_benchmarks(
        benchmark_csv,
        output_dir / "benchmark_plots",
    )
    with loss_outputs["csv"].open(
        newline="", encoding="utf-8"
    ) as file:
        loss_rows = list(csv.DictReader(file))

    lines = [
        "# Track F — Italian Continued Pretraining",
        "",
        "## Question and claim",
        "",
        "Study design: exploratory.",
        "",
        "Compare the original MiniPLE checkpoint with continued "
        "pretraining Run A (100% Italian) and Run B "
        "(75% Italian / 25% English).",
        "",
        "Conclusions: pending actual experimental results.",
        "",
        "## Method",
        "",
        "Use the frozen Track F evaluation protocol. "
        "Report actual consumed CPT tokens and checkpoint identities.",
        "",
        "## Reproduction",
        "",
        "See experiments/evaluate/COMMANDS.md and "
        "experiments/evaluate/configs/evaluation_protocol.json.",
        "",
        "Environment, dataset hashes, checkpoint hashes, "
        "seeds and GPU execution details: to be completed.",
        "",
        "## Results",
        "",
        "### CE/PPL comparison",
        "",
        "| Checkpoint | IT CE | EN CE | IT PPL | EN PPL | "
        "Delta IT CE | Delta EN CE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in loss_rows:
        lines.append(
            f"| {row['checkpoint']} "
            f"| {float(row['it_ce']):.4f} "
            f"| {float(row['en_ce']):.4f} "
            f"| {float(row['it_ppl']):.4f} "
            f"| {float(row['en_ppl']):.4f} "
            f"| {float(row['delta_it_ce']):+.4f} "
            f"| {float(row['delta_en_ce']):+.4f} |"
        )

    lines.extend([
        "",
        "Italian and English CE/PPL are reported separately. "
        "Do not interpret their absolute per-token values "
        "as directly comparable language performance.",
        "",
        benchmark_section,
        "",
        tokenizer_section,
        "",
        "### Training and resource measurements",
        "",
        "| Configuration | Consumed tokens | GPU-hours | "
        "Peak VRAM |",
        "|---|---:|---:|---:|",
        "| Original | Not recorded here | N/A | N/A |",
        "| Run A | To be completed | To be completed | "
        "To be completed |",
        "| Run B | To be completed | To be completed | "
        "To be completed |",
        "",
        "## Interpretation",
        "",
        "To be completed after reviewing the actual results, "
        "including Italian adaptation and English retention.",
        "",
        "## Cost and limitations",
        "",
        "This is an exploratory study. Report actual GPU-hours, "
        "failures, incomplete evaluations and limitations. "
        "Do not treat smoke tests as scientific-full results.",
        "",
        "## Artifact index and references",
        "",
        f"- CE/PPL CSV: {loss_outputs['csv']}",
        f"- Benchmark CSV: {benchmark_csv}",
        f"- Tokenizer statistics: {tokenizer_json}",
        "- Evaluation protocol: "
        "experiments/evaluate/configs/evaluation_protocol.json",
        "",
        "Checkpoint hashes, run logs, training configurations "
        "and dataset provenance: to be completed.",
        "",
    ])

    report_path = output_dir / "REPORT.md"
    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return {
        "report": report_path,
        "loss_outputs": loss_outputs,
        "benchmark_plots": benchmark_plots,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate Track F evaluation reports"
    )
    parser.add_argument(
        "--summary", required=True, type=Path
    )
    parser.add_argument(
        "--output", required=True, type=Path
    )

    parser.add_argument(
        "--benchmark-csv", type=Path, default=None
    )
    parser.add_argument(
        "--tokenizer-json", type=Path, default=None
    )
    args = parser.parse_args()
    complete_report = (
        args.benchmark_csv is not None
        or args.tokenizer_json is not None
    )
    if complete_report:
        if (
            args.benchmark_csv is None
            or args.tokenizer_json is None
        ):
            parser.error(
                "Complete report requires both "
                "--benchmark-csv and --tokenizer-json."
            )

        result = generate_track_f_report(
            summary_path=args.summary,
            benchmark_csv=args.benchmark_csv,
            tokenizer_json=args.tokenizer_json,
            output_dir=args.output,
        )

        print(f"REPORT: {result['report']}")
        print(f"CE/PPL CSV: {result['loss_outputs']['csv']}")
        print(
            "Benchmark plots: "
            f"{len(result['benchmark_plots'])}"
        )

    else:
        result = generate_loss_report(
            args.summary,
            args.output,
        )

        print(
            f"Compared checkpoints: "
            f"{result['checkpoint_count']}"
        )
        print(f"CSV: {result['csv']}")

        for name, path in result["plots"].items():
            print(f"{name}: {path}")

if __name__ == "__main__":
    main()
