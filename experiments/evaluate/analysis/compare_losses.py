import csv
import json
import math
from pathlib import Path

def compare_losses(summary_path, output_csv):
    summary_path = Path(summary_path)
    output_csv = Path(output_csv)
    results = json.loads(summary_path.read_text(encoding="utf-8"))

    if "baseline" not in results:
        raise ValueError("Missing baseline in evaluation results.")

    baseline = results["baseline"]

    def validate_coverage(report, language):
        fields = (
            "split",
            "coverage",
            "expected_full_targets",
        )

        missing = [field for field in fields if field not in report]

        if missing:
            raise ValueError(
                f"Incomplete {language} coverage metadata: {missing}"
            )

        actual = report["evaluated_targets"]
        expected = report["expected_full_targets"]
        coverage = report["coverage"]

        if (
            type(actual) is not int
            or type(expected) is not int
            or actual <= 0
            or expected <= 0
            or actual > expected
        ):
            raise ValueError(
                f"Invalid {language} target coverage."
            )

        correct_coverage = (
            "full" if actual == expected else "partial"
        )

        if coverage != correct_coverage:
            raise ValueError(
                f"Inconsistent {language} coverage: "
                f"declared {coverage}, expected {correct_coverage}."
            )

        if (
            not isinstance(report["split"], str)
            or not report["split"].strip()
        ):
            raise ValueError(
                f"Invalid {language} evaluation split."
            )

    def comparison_signature(result):
        en = result["en"]
        it = result["it"]
        validate_coverage(en, "en")
        validate_coverage(it, "it")

        return (
            result["protocol_id"],
            en["data_sha256"],
            it["data_sha256"],
            en["evaluated_targets"],
            it["evaluated_targets"],
            en.get("split", "legacy-unspecified"),
            it.get("split", "legacy-unspecified"),
            en.get("coverage", "legacy-unspecified"),
            it.get("coverage", "legacy-unspecified"),
            en.get("expected_full_targets"),
            it.get("expected_full_targets"),
        )

    baseline_signature = comparison_signature(baseline)
    baseline_it = float(baseline["it"]["loss"])
    baseline_en = float(baseline["en"]["loss"])

    rows = []

    for name, result in results.items():
        if comparison_signature(result) != baseline_signature:
            raise ValueError(
                f"Incompatible evaluation protocol or datasets for {name}"
            )
        it_loss = float(result["it"]["loss"])
        en_loss = float(result["en"]["loss"])
        it_ppl = float(result["it"]["perplexity"])
        en_ppl = float(result["en"]["perplexity"])

        if not all(math.isfinite(value) for value in (
            it_loss, en_loss, it_ppl, en_ppl
        )):
            raise ValueError(f"Non-finite evaluation metric for {name}.")

        if it_ppl <= 0 or en_ppl <= 0:
            raise ValueError(f"Invalid perplexity for {name}.")


        rows.append({
            "checkpoint": name,
            "it_ce": it_loss,
            "en_ce": en_loss,
            "it_ppl": it_ppl,
            "en_ppl": en_ppl,
            "delta_it_ce": it_loss - baseline_it,
            "delta_en_ce": en_loss - baseline_en,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "checkpoint",
            "it_ce",
            "en_ce",
            "it_ppl",
            "en_ppl",
            "delta_it_ce",
            "delta_en_ce",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return rows
