import csv
import pytest
from experiments.evaluate.analysis.plot_losses import (
    plot_loss_comparison,
)

def test_generates_four_charts(tmp_path):
    csv_path = tmp_path / "comparison.csv"
    output_dir = tmp_path / "plots"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "checkpoint",
                "it_ce",
                "en_ce",
                "it_ppl",
                "en_ppl",
            ],
        )
        writer.writeheader()
        writer.writerows([
            {
                "checkpoint": "baseline",
                "it_ce": 5.2,
                "en_ce": 3.1,
                "it_ppl": 181.27,
                "en_ppl": 22.20,
            },
            {
                "checkpoint": "run_a_best",
                "it_ce": 4.4,
                "en_ce": 3.65,
                "it_ppl": 81.45,
                "en_ppl": 38.47,
            },
            {
                "checkpoint": "run_b_best",
                "it_ce": 4.6,
                "en_ce": 3.25,
                "it_ppl": 99.48,
                "en_ppl": 25.79,
            },
        ])

    paths = plot_loss_comparison(csv_path, output_dir)

    assert len(paths) == 4

    for metric in ("it_ce", "en_ce", "it_ppl", "en_ppl"):
        assert paths[metric].is_file()
        assert paths[metric].stat().st_size > 0


def test_rejects_empty_comparison(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text(
        "checkpoint,it_ce,en_ce,it_ppl,en_ppl\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No comparison results"):
        plot_loss_comparison(csv_path, tmp_path / "plots")
