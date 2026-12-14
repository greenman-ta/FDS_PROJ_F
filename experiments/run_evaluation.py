import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

from experiments.evaluate.evaluation import evaluate_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    """Evaluate a MiniPLE checkpoint on the English and Italian benchmarks."""
    parser = argparse.ArgumentParser(
        description="Run English and Italian benchmark evaluation."
    )

    parser.add_argument(
        "--experiment-id", default="exp00_baseline",
        help="Experiment identifier.",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=REPO_ROOT / "baselines/50b/final_l3_mix.pt",
        help="MiniPLE checkpoint containing model configuration and weights.",
    )
    parser.add_argument(
        "--data-dir", type=Path,
        default=REPO_ROOT / "baselines/validation",
        help="Directory containing the original tokenizer.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Evaluation batch size.",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--limit", type=int,
        help="Maximum number of examples per task for a smoke test.",
    )
    mode.add_argument(
        "--full", action="store_true",
        help="Evaluate all examples in each benchmark.",
    )

    parser.add_argument(
        "--italian-data-dir", type=Path, required=True,
        help="Directory containing Italian validation tokens and metadata.",
    )
    parser.add_argument(
        "--loss-batch-size", type=int, default=4,
        help="Batch size for English and Italian validation loss.",
    )
    parser.add_argument(
        "--loss-device", default="auto",
        help="Device for validation loss: auto, cuda, cpu or mps.",
    )
    parser.add_argument(
        "--loss-dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Precision for validation loss.",
    )

    parser.add_argument("--italian-target-count", type=int, default=None)
    parser.add_argument("--scientific", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory for this evaluation attempt")
    args = parser.parse_args()
    if args.italian_target_count is not None and args.italian_target_count < 1:
        parser.error("--italian-target-count must be positive")
    if args.scientific and not args.full:
        parser.error("--scientific requires --full")

    # Keep the experiment identifier within a single directory name.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment_id):
        parser.error(
            "--experiment-id must start with a letter or digit and contain "
            "only letters, digits, underscores or hyphens."
        )

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    if args.loss_batch_size < 1:
        parser.error("--loss-batch-size must be positive.")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    checkpoint = args.checkpoint.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    italian_data_dir = args.italian_data_dir.expanduser().resolve()
    limit = None if args.full else args.limit
    kind = "full" if args.full else "smoke"

    # Use a new output directory for every run.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_name = f"{args.experiment_id}_{kind}_{timestamp}"
    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else REPO_ROOT / "runs" / run_name)

    print(f"Experiment: {args.experiment_id}", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Evaluation: {kind}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)

    evaluate_model(
        checkpoint=checkpoint,
        data_dir=data_dir,
        italian_data_dir=italian_data_dir,
        output_dir=output_dir,
        experiment_id=args.experiment_id,
        batch_size=args.batch_size,
        limit=limit,
        loss_batch_size=args.loss_batch_size,
        loss_device=args.loss_device,
        loss_dtype=args.loss_dtype,
        italian_target_count=args.italian_target_count,
        scientific=args.scientific,
    )

    print(f"Evaluation completed. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()