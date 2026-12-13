
# Evaluation CLI Integration

**Integrated on `codex/integration`, 12 December 2026.** The instructions below document the original handoff. `--italian-target-count`, `--scientific` and the additional fresh-directory option `--output-dir` are implemented in the existing CLI. See [the workflow runbook](../../docs/TRACK_F_RUNBOOK.md).


## Ownership and scope

The public entry point is `experiments/run_evaluation.py`.
It belongs to the project coordinator and must not be modified
directly by the evaluation branch.

The evaluation coordinator already supports:

```python
def evaluate_model(
    checkpoint,
    data_dir,
    italian_data_dir,
    output_dir,
    experiment_id,
    batch_size=1,
    limit=None,
    loss_batch_size=4,
    loss_device="auto",
    loss_dtype="auto",
    italian_target_count=None,
    scientific=False,
):
    ...
```

This document specifies the minimal required change to the
shared CLI. No new evaluation runner or scoring pipeline is needed.

## 1. Add parser arguments

Add the following arguments to the existing parser in
`experiments/run_evaluation.py`:

```python
parser.add_argument(
    "--italian-target-count",
    type=int,
    default=None,
    help="Number of Italian dev targets for loss evaluation.",
)

parser.add_argument(
    "--scientific",
    action="store_true",
    help="Require complete scientific CE and benchmark coverage.",
)
```

The existing mutually exclusive `--full` and `--limit` arguments
must remain unchanged.

## 2. Add argument validation

After `args = parser.parse_args()` and alongside the existing
input checks, add:

```python
if (
    args.italian_target_count is not None
    and args.italian_target_count < 1
):
    parser.error("--italian-target-count must be positive.")

if args.scientific and not args.full:
    parser.error("--scientific requires --full.")

if args.scientific and args.limit is not None:
    parser.error("--scientific cannot be used with --limit.")
```

`--scientific` is opt-in. The default remains `False`, preserving
the existing smoke and exploratory evaluation paths.

`--full` controls unlimited benchmark coverage, not Italian dev
loss coverage. Full dev loss coverage must be explicitly requested
or resolved by the scientific evaluation coordinator.

## 3. Forward arguments to evaluate_model

In the existing `evaluate_model(...)` call, add:

```python
italian_target_count=args.italian_target_count,
scientific=args.scientific,
```

Do not duplicate the scientific protocol checks in the parser.
The evaluation coordinator is responsible for validation of:

- Benchmark batch size 8, zero-shot scoring and unlimited coverage.
- Italian dev CE coverage of 2,000,000 target tokens.
- English frozen CE coverage of 262,144 target tokens.
- Original task definitions, preprocessing, revisions and scoring.
- Protocol identity, source data and resolved execution metadata.

The scientific run must produce `evaluation_kind="scientific_full"`
with a nonempty `protocol_id`. The existing coordinator performs
these checks when `scientific=True` is forwarded.

## 4. Scientific baseline example

**Executable on the integrated branch after preparing the real corpus. This is not a completed GPU run.**

Run from the repository root, with `CPT_IT_TOKENS` pointing to
the final Italian corpus's `it/tokens` directory:

```bash
python -m experiments.run_evaluation \
  --experiment-id exp00_base50b \
  --checkpoint baselines/50b/final_l3_mix.pt \
  --data-dir baselines/validation \
  --italian-data-dir "$CPT_IT_TOKENS" \
  --full \
  --scientific \
  --batch-size 8 \
  --loss-batch-size 4 \
  --loss-device cuda \
  --loss-dtype bf16 \
  --italian-target-count 2000000
```

For Run A and Run B development evaluation, use the same
scientific options with their respective checkpoints and
experiment identifiers.

The public CLI creates a fresh output directory for each
attempt. A successful scientific run should produce:

- `run.json` with completed status and execution metadata.
- Original benchmark and loss component outputs.
- `evaluation.json` with scientific-full classification,
  protocol identity, actual CE coverage and resolved settings.
- `summary.txt`.

The default `italian_target_count=None` retains the historical
262,144-target dev prefix outside scientific mode. Such results
must not be represented as full scientific dev coverage.

## 5. Final Italian test

The reserved Italian test set is evaluated only for the original
model and final Run A/Run B checkpoints, after development and
checkpoint selection are complete.

Use the existing
`experiments.evaluate.evaluation.evaluate_italian_test`
Python API. Do not add a second public CLI or run the test during
training monitoring.

The exact command and fresh-attempt output policy are documented
in `experiments/evaluate/COMMANDS.md`.

## 6. Verification and handoff

The coordinator should verify that both new flags appear in:

```bash
python -m experiments.run_evaluation --help
```

After integration, a scientific invocation must reach
`evaluate_model(scientific=True, italian_target_count=2000000)`.
A smoke invocation using `--limit` must remain available.

Evaluation-side CPU tests:

```bash
python -m pytest experiments/evaluate/tests/test_evaluation.py -q
```

No scientific GPU execution has been completed by this document.
