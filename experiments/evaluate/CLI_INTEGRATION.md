# Evaluation CLI Integration
## Scope
The public evaluation entry point is
`experiments/run_evaluation.py`.

This file is shared and must be modified by the project
coordinator, not by the evaluation branch.

## Italian dev loss coverage
`experiments/evaluate/evaluation.py` supports:

```python
evaluate_model(
    ...,
    italian_target_count: int | None = None,
)
```

The argument is forwarded through `evaluate_losses()`
to `evaluate_italian_checkpoint()`.

The scientific Italian dev evaluation uses 2,000,000
target tokens. English frozen loss evaluation remains
fixed at 262,144 targets.

## Requested CLI change
Add an optional argument to the existing parser:

```python
parser.add_argument(
    "--italian-target-count",
    type=int,
    default=None,
    help="Number of Italian dev targets for loss evaluation",
)
```

Forward it to the existing `evaluate_model()` invocation:

```python
italian_target_count=args.italian_target_count,
```

Do not replace the existing evaluation CLI or change
benchmark task definitions.

The current `--full` flag controls benchmark coverage.
It must not implicitly change Italian loss coverage.

## Example
After the coordinator applies the CLI change, an
evaluation can request complete Italian dev coverage
by passing:

```text
--italian-target-count 2000000
```

The default `None` preserves the scorer's legacy
262,144-target behavior and must be identified as
prefix/smoke coverage rather than complete dev coverage.

## Verification
The evaluator records requested coverage in run
metadata and actual evaluated targets in its loss
report and human-readable summary.

CPU forwarding tests:

```bash
python -m pytest experiments/evaluate/tests/test_evaluation.py -v
```
