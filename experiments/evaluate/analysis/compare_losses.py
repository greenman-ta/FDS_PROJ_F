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
    def comparison_signature(result):
        return (
            result["protocol_id"],
            result["en"]["data_sha256"],
            result["it"]["data_sha256"],
            result["en"]["evaluated_targets"],
            result["it"]["evaluated_targets"],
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

        if not math.isfinite(it_loss) or not math.isfinite(en_loss):
            raise ValueError(f"Non-finite loss for {name}.")

        rows.append({
            "checkpoint": name,
            "it_ce": it_loss,
            "en_ce": en_loss,
            "it_ppl": float(result["it"]["perplexity"]),
            "en_ppl": float(result["en"]["perplexity"]),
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
