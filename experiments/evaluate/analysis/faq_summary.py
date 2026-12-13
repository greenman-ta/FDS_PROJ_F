"""Summarize the six official FAQ prompts without conflating answer formats."""

import csv
import math
from pathlib import Path

TEXT_PROMPTS = (1, 2, 5, 6)
LETTER_PROMPTS = (3, 4)
PREFIX = "evalita-mp_faq_prompt-"


def summarize_faq(rows, output_csv):
    groups = {}
    for row in rows:
        if row.get("language") != "it" or not row["task"].startswith(PREFIX) or row["metric"] != "acc":
            continue
        number = int(row["task"][len(PREFIX):])
        if number not in range(1, 7):
            raise ValueError("Unexpected FAQ prompt")
        key = (row["experiment_id"], row["checkpoint_sha256"])
        group = groups.setdefault(key, {})
        if number in group:
            raise ValueError("Duplicate FAQ prompt for the same checkpoint")
        group[number] = row
    results = []
    for (experiment, digest), group in groups.items():
        if set(group) != set(range(1, 7)):
            raise ValueError("FAQ summary requires all six original prompts")
        counts = {int(row["n_examples"]) for row in group.values() if row.get("n_examples") not in (None, "")}
        if len(counts) != 1 or next(iter(counts)) < 1 or any(row.get("n_examples") in (None, "") for row in group.values()):
            raise ValueError("FAQ prompts must have recorded equal sample counts")
        positions = {row.get("cpt_tokens_total") for row in group.values()}
        protocols = {row.get("protocol_id") for row in group.values()}
        if len(positions) != 1 or len(protocols) != 1:
            raise ValueError("Inconsistent FAQ checkpoint position or protocol")
        scores = {number: float(row["value"]) for number, row in group.items()}
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
            raise ValueError("Invalid FAQ accuracy")
        results.append({"experiment_id": experiment, "checkpoint_sha256": digest,
                        "cpt_tokens_total": next(iter(positions)), "n_examples_per_prompt": next(iter(counts)),
                        **{f"prompt_{number}": scores[number] for number in range(1, 7)},
                        "mean_all_six": sum(scores.values()) / 6,
                        "mean_text_answers_1_2_5_6": sum(scores[i] for i in TEXT_PROMPTS) / 4,
                        "mean_letters_3_4": sum(scores[i] for i in LETTER_PROMPTS) / 2})
    if results:
        path = Path(output_csv); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader(); writer.writerows(results)
    return results
