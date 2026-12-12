import argparse
from pathlib import Path
from experiments.evaluate.analysis.compare_losses import compare_losses
from experiments.evaluate.analysis.plot_losses import plot_loss_comparison
import csv
import math
import json
from experiments.evaluate.analysis.plot_benchmarks import plot_benchmarks
from experiments.evaluate.analysis.plot_training_curves import (
    plot_training_curves,
)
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
            "| Experiment | Task | Metric | Accuracy | Std. error | N examples |",
            "|---|---|---|---:|---:|---:|",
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
            n_examples = row.get("n_examples", "")

            if n_examples in ("", None):
                formatted_n_examples = "N/A"
            else:
                try:
                    parsed_n = int(n_examples)
                except (TypeError, ValueError):
                    raise ValueError(
                        "Invalid benchmark n_examples."
                    ) from None

                if (
                    parsed_n < 0
                    or str(parsed_n) != str(n_examples)
                ):
                    raise ValueError(
                        "Invalid benchmark n_examples."
                    )

                formatted_n_examples = str(parsed_n)
            lines.append(
                f"| {row['experiment_id']} "
                f"| {row['task']} "
                f"| {row['metric']} "
                f"| {float(row['value']):.4f} "
                f"| {formatted_stderr} "
                f"| {formatted_n_examples} |"
            )
            n_examples = row.get("n_examples", "")

            if n_examples in ("", None):
                formatted_n_examples = "N/A"
            else:
                try:
                    parsed_n = int(n_examples)
                except (TypeError, ValueError):
                    raise ValueError(
                        "Invalid benchmark n_examples."
                    ) from None

                if (
                    parsed_n < 0
                    or str(parsed_n) != str(n_examples)
                ):
                    raise ValueError(
                        "Invalid benchmark n_examples."
                    )

                formatted_n_examples = str(parsed_n)

        lines.append("")

    return "\n".join(lines)

def format_evaluation_status(csv_path):
    """Format run statuses without hiding failed or partial evaluations."""
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    required = {
        "run_id",
        "experiment_id",
        "status",
        "evaluation_kind",
        "en_coverage",
        "it_coverage",
        "en_targets",
        "it_targets",
        "reason",
    }

    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Incomplete evaluation status CSV schema.")

    if not rows:
        raise ValueError("No evaluation statuses available.")

    lines = [
        "## Evaluation execution status",
        "",
        "| Experiment | Run | Status | Kind | EN coverage | "
        "IT coverage | EN targets | IT targets | Reason |",
        "|---|---|---|---|---|---|---:|---:|---|",
    ]

    for row in rows:
        if row["status"] not in {
            "completed", "failed", "interrupted",
            "running", "incomplete",
        }:
            raise ValueError("Invalid evaluation execution status.")

        for key in ("en_coverage", "it_coverage"):
            if row[key] not in {"full", "partial", "unknown"}:
                raise ValueError(f"Invalid {key}.")

        values = [
            row["experiment_id"],
            row["run_id"],
            row["status"],
            row["evaluation_kind"],
            row["en_coverage"],
            row["it_coverage"],
            row["en_targets"] or "N/A",
            row["it_targets"] or "N/A",
            row["reason"] or "—",
        ]

        if any("\n" in str(value) or "|" in str(value) for value in values):
            raise ValueError("Unsafe Markdown table value.")

        lines.append("| " + " | ".join(values) + " |")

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
        "### Word segmentation",
        "",
        "| Metric | IT dev | EN reference |",
        "|---|---:|---:|",
    ])

    segmentation_metrics = [
        ("Words", "words", None),
        ("One token", "word_splits", "one_token"),
        ("Two tokens", "word_splits", "two_tokens"),
        ("Three or more tokens", "word_splits", "three_or_more_tokens"),
    ]

    for label, field, subfield in segmentation_metrics:
        values = []

        for language in expected_languages:
            stats = results[language]

            if field not in stats:
                raise ValueError(
                    f"Missing tokenizer statistic: {language}/{field}"
                )

            if subfield is None:
                value = stats[field]
            else:
                distribution = stats[field]
                if not isinstance(distribution, dict) or subfield not in distribution:
                    raise ValueError(
                        f"Missing tokenizer segmentation: {language}/{subfield}"
                    )
                value = distribution[subfield]

            values.append(render(value))

        lines.append(
            f"| {label} | {values[0]} | {values[1]} |"
        )

    lines.append("")
    lines.extend([
        "",
        "Word fertility uses whitespace-delimited words tokenized "
        "individually without special tokens.",
        "The byte-fallback share is not applicable to the original "
        "ByteLevel BPE tokenizer because explicit byte fallback is disabled.",
        "",
    ])

    return "\n".join(lines)


def format_tokenizer_provenance(json_path):
    """Format saved tokenizer and raw-data provenance."""

    json_path = Path(json_path)

    if not json_path.is_file():
        raise FileNotFoundError(json_path)

    with json_path.open(encoding="utf-8") as file:
        provenance = json.load(file)

    expected_languages = ("it_dev", "en_reference")

    if not isinstance(provenance, dict):
        raise ValueError("Invalid tokenizer provenance.")

    lines = [
        "## Data and tokenizer provenance",
        "",
        "| Property | IT dev | EN reference |",
        "|---|---|---|",
    ]

    fields = [
        ("Raw document source", "raw_path"),
        ("Raw SHA-256", "raw_sha256"),
        ("Tokenizer", "tokenizer_path"),
        ("Tokenizer SHA-256", "tokenizer_sha256"),
    ]

    for language in expected_languages:
        if language not in provenance:
            raise ValueError(f"Missing provenance: {language}")

        entry = provenance[language]

        if not isinstance(entry, dict):
            raise ValueError(f"Invalid provenance: {language}")

        if entry.get("source_role") != language:
            raise ValueError(f"Invalid source role: {language}")

    for label, field in fields:
        values = []

        for language in expected_languages:
            value = provenance[language].get(field)

            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"Missing provenance field: {language}/{field}"
                )

            if "\n" in value or "|" in value:
                raise ValueError("Unsafe provenance table value.")

            values.append(value)

        lines.append(
            f"| {label} | {values[0]} | {values[1]} |"
        )

    lines.extend(["", "### Sampling policy", ""])

    for language in expected_languages:
        sampling = provenance[language].get("sampling")

        if not isinstance(sampling, dict):
            raise ValueError(f"Missing sampling policy: {language}")

        method = sampling.get("method")
        document_limit = sampling.get("document_limit")

        if method != "all_documents_in_saved_raw_split":
            raise ValueError("Unexpected tokenizer sampling method.")

        if document_limit is not None:
            raise ValueError("Unexpected tokenizer document limit.")

        lines.append(
            f"- {language}: all documents in the saved raw split; "
            "no subsampling."
        )

    lines.append("")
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
    status_csv=None,
    tokenizer_provenance_json=None,
):

    output_dir = Path(output_dir)
    benchmark_csv = Path(benchmark_csv)
    tokenizer_json = Path(tokenizer_json)

    benchmark_section = format_benchmark_results(benchmark_csv)
    tokenizer_section = format_tokenizer_results(tokenizer_json)

    provenance_section = (
        format_tokenizer_provenance(tokenizer_provenance_json)
        if tokenizer_provenance_json is not None
        else (
            "## Data and tokenizer provenance\n\n"
            "Provenance file not supplied. Dataset and tokenizer "
            "identities cannot be verified from this report."
        )
    )

    status_section = (
        format_evaluation_status(status_csv)
        if status_csv is not None
        else (
            "## Evaluation execution status\n\n"
            "Not supplied: failed, interrupted and incomplete runs "
            "cannot be assessed from benchmark metrics alone."
        )
    )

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
        status_section,
        "",
        tokenizer_section,
        "",
        provenance_section,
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
    parser.add_argument(
        "--status-csv", type=Path, default=None
    )
    parser.add_argument(
        "--training-curves-csv",
        type=Path,
        default=None,
        help="Offline CPT monitoring curves CSV.",
    )
    parser.add_argument(
        "--tokenizer-provenance-json",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if (
        args.tokenizer_provenance_json is not None
        and (
            args.benchmark_csv is None
            or args.tokenizer_json is None
        )
    ):
        parser.error(
            "--tokenizer-provenance-json requires "
            "--benchmark-csv and --tokenizer-json."
        )

    if args.status_csv is not None and (
        args.benchmark_csv is None or args.tokenizer_json is None
    ):
        parser.error(
            "--status-csv requires --benchmark-csv and --tokenizer-json."
        )
        parser.add_argument(
            "--training-curves-csv",
            type=Path,
            default=None,
            help="Offline CPT monitoring curves CSV.",
        )
    if args.training_curves_csv is not None and (
        args.benchmark_csv is None
        or args.tokenizer_json is None
    ):
        parser.error(
            "--training-curves-csv requires "
            "--benchmark-csv and --tokenizer-json."
        )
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
            status_csv=args.status_csv,
            tokenizer_provenance_json=args.tokenizer_provenance_json,
        )

        if args.training_curves_csv is not None:
            curve_dir = args.output / "training_curves"
            curve_plots = plot_training_curves(
                args.training_curves_csv,
                curve_dir,
            )
            curve_section = [
                "",
                "## Continued pretraining learning curves",
                "",
                "The horizontal axis represents actual additional "
                "CPT tokens consumed, not optimizer steps.",
                "",
                "The original model is shown at zero additional "
                "CPT tokens. Missing monitoring events are not "
                "interpolated.",
                "",
            ]
            for language, split in (
                ("it", "Italian dev"),
                ("en", "English frozen"),
            ):
                curve_section.extend([
                    f"### {split}",
                    "",
                ])

                for metric, label in (
                    ("loss", "Cross-entropy"),
                    ("perplexity", "Perplexity"),
                ):
                    filename = (
                        f"{language}_{metric}_vs_cpt_tokens.png"
                    )
                    relative_path = (
                        Path("training_curves") / filename
                    )

                    curve_section.extend([
                        f"**{label}**",
                        "",
                        f"![{split} {label}]({relative_path.as_posix()})",
                        "",
                    ])

            report_path = result["report"]

            with report_path.open("a", encoding="utf-8") as file:
                file.write("\n".join(curve_section) + "\n")

            print(f"Training curve plots: {len(curve_plots)}")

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
