# Track F — Evaluation & Analysis Commands

Integration status (12 December 2026): the existing CLI now accepts `--scientific`, `--italian-target-count` and a fresh `--output-dir`. For the complete sequential workflow, automatic ledger, FAQ summaries and report/package generation, use [TRACK_F_RUNBOOK.md](../../docs/TRACK_F_RUNBOOK.md). Historical test counts below refer to the earlier collaborator handoff.

## 1. Environment
All commands are intended to run from the repository root (`FDS_PROJ_F`).

```bash
source .venv/bin/activate
```

Run Python modules with `python -m` to preserve repository-root imports.

**Execution environment:** local macOS ARM64, Python virtual environment. GPU evaluations are executed separately by the project coordinator.

## 2. CPU tests — VERIFIED
```bash
python -m pytest experiments/evaluate/tests/ -q
```
Local validation on 10 December 2026: **136 tests passed**.

Tests cover Italian dev/test loss, coverage validation, evaluation protocol, monitoring, checkpoint evaluation, benchmark collection, plotting and tokenizer statistics.

## 3. Evaluation CLI — HELP VERIFIED
```bash
python -m experiments.run_evaluation --help
```
Currently supported arguments include:

- `--experiment-id`, `--checkpoint`, `--data-dir`
- `--italian-data-dir`
- `--batch-size`, `--limit`, `--full`
- `--loss-batch-size`, `--loss-device`, `--loss-dtype`

The public CLI now exposes configurable Italian dev coverage and scientific validation. Final Italian test evaluation uses the existing `evaluate_italian_test` API, called only at the end by the workflow. The changes specified by `CLI_INTEGRATION.md` are integrated on `integration`.
Do not modify `experiments/run_evaluation.py` within the evaluation collaborator's scope.

## 4. Scientific evaluation — NOT EXECUTED
With the CLI integration applied, Daniele can run the baseline and selected A/B checkpoints using the frozen scientific protocol.
Required scientific settings:
- Zero-shot benchmark evaluation.
- Full examples for every configured benchmark.
- Benchmark batch size: 8.
- English frozen CE coverage: 262,144 targets.
- Italian dev CE coverage: 2,000,000 targets.
- Italian test CE coverage: 5,000,000 targets, final evaluation only.
- Same evaluation settings and dataset identities for baseline, A and B.

The current public CLI can be inspected with:
```bash
python -m experiments.run_evaluation --help
```
Its existing `--full` flag refers to full benchmark coverage, not full Italian CE coverage.
GPU checkpoint commands must be checked against the integrated CLI before execution. No GPU evaluation is claimed here.

## 5. Benchmark metric collection — CLI VERIFIED
```bash
python -m experiments.evaluate.analysis.collect_benchmarks \
  --evaluations PATH_TO_BASELINE_EVALUATION.json PATH_TO_A_EVALUATION.json PATH_TO_B_EVALUATION.json \
  --output OUTPUT_DIR/benchmark_metrics.csv
```

Replace placeholders with actual evaluation JSON paths.
The collector extracts available accuracy metrics, standard errors and sample counts where provided, preserves experiment identifiers and distinguishes evaluation coverage classes.

Incomplete scientific benchmark reports are rejected rather than silently treated as complete.

## 6. Tokenizer statistics — CLI AND CPU TESTS VERIFIED
Analyze only the Italian development raw split and the English frozen reference raw split.

```bash
python -m experiments.evaluate.analysis.tokenizer_stats \
  --it-dev DATASET_ROOT/it/raw/dev.jsonl.gz \
  --en-reference DATASET_ROOT/en/reference/reference.jsonl.gz \
  --it-metadata DATASET_ROOT/it/tokens/metadata.json \
  --en-metadata DATASET_ROOT/en/tokens/metadata.json \
  --tokenizer baselines/validation/tokenizer.json \
  --output OUTPUT_DIR/tokenizer
```

Outputs:
- `tokenizer_stats.json`
- `tokenizer_stats.csv`
- `tokenizer_provenance.json`

The original 32,768-token nanochat tokenizer is used. Statistics include token/character and token/byte ratios, document lengths, word fertility, segmentation fractions, context-length coverage and round-trip failures.
The tokenizer uses byte-level BPE without explicit byte fallback; the byte-fallback share is recorded as not applicable.
Never use Italian test documents for tokenizer analysis.
The genuine raw corpora were not available during the local implementation. Only synthetic CPU fixtures have been tested.

## 7. Offline analysis
The analysis modules are located under:

```text
experiments/evaluate/analysis/
```
Available implementations include:
- `collect_benchmarks.py`
- `plot_benchmarks.py`
- `compare_losses.py`
- `plot_losses.py`
- `generate_report.py`
- `tokenizer_stats.py`

### Benchmark plots
Generate plots from the collected benchmark CSV:

```bash
python -m experiments.evaluate.analysis.plot_benchmarks \
  --csv OUTPUT_DIR/benchmark_metrics.csv \
  --output OUTPUT_DIR/benchmark_plots
```
Plots are organized by evaluation kind (`scientific_full`,
`exploratory`, `smoke`) and by language, task and metric.
Standard-error bars are included when available for every
experiment in the comparison.

### CE/PPL report
Generate the CE/PPL comparison report from a saved loss summary:

```bash
python -m experiments.evaluate.analysis.generate_report \
  --summary OUTPUT_DIR/summary.json \
  --output OUTPUT_DIR/loss_report
```
The summary must be produced by the compatible CE/PPL
comparison pipeline; do not pass a benchmark CSV or an
individual checkpoint evaluation JSON as the summary.


### Complete Track F report

Once compatible CE/PPL summaries, benchmark metrics and tokenizer
statistics are available, generate the combined report:

```bash
python -m experiments.evaluate.analysis.generate_report \
  --summary OUTPUT_DIR/summary.json \
  --benchmark-csv OUTPUT_DIR/benchmark_metrics.csv \
  --tokenizer-json OUTPUT_DIR/tokenizer/tokenizer_stats.json \
  --output OUTPUT_DIR/final_report
```

This creates:

- `TECHNICAL_REPORT.md`, following `templates/REPORT.md`.
- `loss_comparison.csv` and CE/PPL plots.
- Benchmark plots separated by evaluation kind.

The command has been checked through CLI help and CPU integration
tests using synthetic inputs. It has not been executed with
the actual scientific evaluation outputs.

Missing training metadata, GPU costs and experiment conclusions
must be completed using genuine run artifacts. Smoke tests and
exploratory evaluations must not be presented as complete scientific
results.


### Protocol validation
The protocol module does not expose a command-line interface.
Run its Python API from the repository root:

```bash
python - <<'PY'
from experiments.evaluate.protocol import load_protocol

protocol = load_protocol()

print("Protocol loaded and validated.")
print("Protocol ID:", protocol.get("protocol_id"))
print("Italian dev targets:", protocol["it_dev_targets"])
print("English reference targets:", protocol["english_frozen_targets"])
PY
```

Check the exact field names against the frozen protocol before
relying on the printed values.

These consume saved reports or raw documents and do not require loading a MiniPLE checkpoint.
Before running the analysis on real outputs, verify the CLI arguments of each module and the identity and completeness of the input reports.
Scientific-full, exploratory and smoke results must remain distinguishable. Italian and English benchmark accuracies must be compared within their own languages and tasks.

## 8. Execution status

| Component | Status |
|---|---|
| Local CPU unit/integration tests | Verified: 129 passed |
| Main evaluation CLI help | Verified |
| Benchmark collector CLI help | Verified |
| Tokenizer statistics CLI help | Verified |
| Scientific GPU evaluation | Not executed |
| Italian final test evaluation | Not executed |
| Real-corpus tokenizer statistics | Not executed |
| Final experimental plots and report | Not executed |

All scientific GPU executions and final-data inputs must be coordinated with Daniele. Do not represent unexecuted commands or synthetic results as completed experiments.

## Evaluation status and complete Track F report
Run all commands from the repository root with the evaluation
environment activated.

### Collect evaluation statuses
Given saved evaluation directories containing `run.json` and,
when completed successfully, `evaluation.json`:

```bash
python -m experiments.evaluate.analysis.collect_status \
  --runs OUTPUT_DIR/baseline OUTPUT_DIR/run_a OUTPUT_DIR/run_b \
  --output OUTPUT_DIR/evaluation_status.csv
```

The status CSV records completed, failed, interrupted, running
and incomplete executions, plus English and Italian CE coverage
(full, partial or unknown).

The status collector does not invent missing evaluation metrics.

### Generate complete report
First generate the CE/PPL summary, benchmark CSV and tokenizer
statistics using the commands documented above.

Then run:
```bash
python -m experiments.evaluate.analysis.generate_report \
  --summary OUTPUT_DIR/summary.json \
  --benchmark-csv OUTPUT_DIR/benchmark_metrics.csv \
  --tokenizer-json OUTPUT_DIR/tokenizer/tokenizer_stats.json \
  --tokenizer-provenance-json OUTPUT_DIR/tokenizer/tokenizer_provenance.json \
  --status-csv OUTPUT_DIR/evaluation_status.csv \
  --output OUTPUT_DIR/final_report
```
The output includes:
- `TECHNICAL_REPORT.md` containing CE/PPL, benchmark results, sample counts
  when available, tokenizer statistics, provenance and run statuses.
- `loss_comparison.csv` and CE/PPL plots.
- Benchmark plots separated by evaluation kind.

The report distinguishes `scientific_full`, `exploratory` and
`smoke` benchmark results. Failed and incomplete evaluations
are surfaced separately from numeric results.

### Execution evidence
Verified locally on macOS ARM64 with Python 3.10:
- 158 CPU tests passing.
- Report generation and status/provenance integration tested
  with synthetic fixtures.
- CLI argument availability checked using `--help`.

Not yet executed locally:
- Full scientific evaluation of the original MiniPLE checkpoint.
- GPU evaluation of continued-pretraining Runs A and B.
- Final Italian test evaluation and real experimental report.

These require actual prepared datasets, checkpoints and the
evaluation environment. GPU execution remains coordinated by
Daniele.

Synthetic test results must not be reported as scientific results.

## Final Italian test evaluation (reserved holdout)
The Italian test set is reserved for the concluding scientific evaluation of the original model and final Run A/Run B checkpoints.

Do not evaluate the test split during training monitoring, development, model selection or hyperparameter tuning.

The test-only API is already implemented in
`experiments.evaluate.evaluation.evaluate_italian_test`.
No additional public CLI is required.

### Environment variables
Run from the repository root with the evaluation environment active.
Set these variables to the real prepared data and selected checkpoint:

```bash
export CPT_IT_TOKENS="/path/to/final_corpus/it/tokens"
export CPT_TEST_CHECKPOINT="/path/to/selected/checkpoint.pt"
export CPT_TEST_OUTPUT="/path/to/new/test_attempt_directory"
```

`CPT_IT_TOKENS` must contain the test token file, tokenizer and
validated metadata. `CPT_TEST_CHECKPOINT` identifies exactly one
original/final-A/final-B checkpoint.

`CPT_TEST_OUTPUT` must refer to a directory that does not exist yet.
Use a new directory for every attempt, including retries.

### Run the final test
```bash
python - <<'PY'
import os
from pathlib import Path
from experiments.evaluate.evaluation import evaluate_italian_test

evaluate_italian_test(
    checkpoint=Path(os.environ["CPT_TEST_CHECKPOINT"]),
    italian_data_dir=Path(os.environ["CPT_IT_TOKENS"]),
    output_dir=Path(os.environ["CPT_TEST_OUTPUT"]),
    target_count=5_000_000,
    batch_size=4,
    device_spec="cuda",
    dtype_spec="bf16",
)
PY
```
Execute separately for original, final A and final B using distinct output directories.

### Expected artifacts and provenance
Each attempt produces `run.json`, with the explicit
`italian_test_only` evaluation kind and execution status.

A successful attempt also produces:
- `italian_test_loss.json` with full-vocabulary CE/PPL, actual
  evaluated targets, checkpoint/data/tokenizer hashes and
  resolved device/dtype/backend settings.
- `italian_test_loss.log` with the original evaluator output.

The full scientific Italian test covers 5,000,000 target tokens, including the correctly weighted final partial sequence.

The status collector reads `italian_test_loss.json` for test-only attempts without requiring English or development evaluation files.

Use the existing status collector to include the final-test attempt directories in `evaluation_status.csv`.

No real GPU test evaluation has been executed by the CPU tests.

## Offline scientific loss comparison
Generate `summary.json` from three previously completed
`scientific_full` evaluation attempts.

Run from the repository root:
```bash
python -m experiments.evaluate.analysis.build_loss_summary \
  --baseline /path/to/baseline/evaluation_attempt \
  --run-a /path/to/run_a/evaluation_attempt \
  --run-b /path/to/run_b/evaluation_attempt \
  --training-dirs /path/to/training/run_a /path/to/training/run_b \
  --output /path/to/reports/summary.json
```
Each input directory must contain:
- `run.json` with status `completed`.
- `evaluation.json` with the matching run/checkpoint identity.
- Full EN frozen and IT dev loss measurements under `loss`.

The adapter reads only saved JSON files. It does not reload checkpoints or rerun model evaluation.

The baseline and both CPT runs must use compatible protocol, tokenizer, datasets, target coverage and loss execution settings.

Generate the loss comparison CSV:
```bash
python - <<'PY'
from experiments.evaluate.analysis.compare_losses import compare_losses

compare_losses(
    "/path/to/reports/summary.json",
    "/path/to/reports/loss_comparison.csv",
)
PY
```
The reserved Italian test results are separate and must not be included in this development-loss comparison.

## Offline CPT learning curves
Build learning curves from the actual validation events recorded during continued pretraining.

The original scientific-full evaluation is used as the baseline at zero additional CPT tokens. Run A and Run B are read from their saved `training.jsonl` and `resolved_config.json` files.

No model checkpoint is loaded and no GPU evaluation is executed.

### Collect monitoring results
Run from the repository root:
```bash
python -m experiments.evaluate.analysis.collect_training_curves \
  --summary /path/to/reports/summary.json \
  --run-a /path/to/training/run_a \
  --run-b /path/to/training/run_b \
  --output /path/to/reports/training_curves.csv
```
The collector preserves actual `consumed_tokens.total`, `consumed_tokens.it` and `consumed_tokens.en` values.

Only `validation` events become curve points. Training and replayed training events are excluded. Missing validation points are never interpolated.

The CSV includes experiment/run identity, evaluation split, CE/PPL, target coverage, protocol, dataset hash and available provenance metadata.

### Generate the four learning-curve plots
```bash
python -m experiments.evaluate.analysis.plot_training_curves \
  --csv /path/to/reports/training_curves.csv \
  --output-dir /path/to/reports/training_curves
```
This produces:
- `it_loss_vs_cpt_tokens.png`
- `it_perplexity_vs_cpt_tokens.png`
- `en_loss_vs_cpt_tokens.png`
- `en_perplexity_vs_cpt_tokens.png`
Run A and Run B are compared using actual additional CPT tokens on the horizontal axis.

### Include curves in the complete scientific report
Add the following option to the existing complete-report command:
```bash
--training-curves-csv /path/to/reports/training_curves.csv
```
The complete report still requires `--summary`, `--output`,
`--benchmark-csv` and `--tokenizer-json`.
The four curves are added to `TECHNICAL_REPORT.md`, alongside the existing endpoint loss comparisons and benchmark figures.

Monitoring results are development measurements, not reserved Italian test measurements.


## Registry-backed checkpoint analysis and learning-curve coverage

The summary CLI now requires `--training-dirs`: each directory must contain
`checkpoints.json` and `resolved_config.json`. All non-baseline evaluations must
match exactly one registry entry by checkpoint SHA256. The registry records actual
`cpt_metadata.consumed_tokens`; the legacy EN `training_tokens` is not used as a CPT
coordinate. Nominal requested milestones remain separate from actual counts.
Evaluation IDs and training IDs remain separate. The original baseline is at zero.
No model loading or scoring is performed by these analysis commands.

For benchmark aggregation, including multiple evaluated milestones:

```bash
python -m experiments.evaluate.analysis.collect_benchmarks \
  --evaluations /path/to/baseline/evaluation.json /path/to/milestone_a/evaluation.json /path/to/milestone_b/evaluation.json \
  --baseline-evaluation /path/to/baseline/evaluation.json \
  --training-dirs /path/to/training/run_a /path/to/training/run_b \
  --output /path/to/reports/benchmark_metrics.csv
```

Use these registry arguments for scientific milestone reporting. Legacy API calls
without registry directories remain readable, but have no resolved CPT coordinates;
benchmark CSV rows explicitly mark `position_source=unresolved`.
The Python `build_loss_summary` API accepts an arbitrary mapping of milestone labels
to completed evaluation directories, plus `training_dirs=[...]`, for more than A/B.

The curve collector keeps `run_role` (`baseline`, `run_a`, `run_b`) separate from the
real `experiment_id` in `resolved_config.json`. `--run-a` must refer to the IT-only
configuration (`include_english=false`), `--run-b` to replay (`true`). Directory names
identify training attempts; experiment IDs need not equal these aliases.

The collector writes `training_curves.csv` **and** `training_curves.metadata.json`.
Keep both together: the metadata contains the CSV hash, configured warmup/cooldown,
peak AdamW/Muon LR, observed coverage, logged progress and missing due monitors.
The plotter/report automatically load this sidecar and reject mismatched pairs.
Old CSVs must be regenerated with the updated collector.

An empty monitoring log is explicitly marked `no_monitoring`; a trajectory that has
not reached its final observation is `partial`. Missing due thresholds are listed,
and curves are split into segments rather than drawing a line across a missing
monitor. Future thresholds are not treated as missing. Actual logged CPT counts
remain the x coordinates, including when a requested threshold is overshot.
`complete_observations` describes monitoring coverage, not successful job completion.
Replay updates do not add scientific observations. Warmup-end and cooldown-start
markers come from each resolved configuration, and the report lists configured LR
peaks (not a claim that LR was constant or that these were measured per-update LRs).

## Native FAQ and automatic evidence

The protocol `track-f-evaluation-v3-faq` preserves the four translated IT tasks and adds all six unchanged Evalita-LLM FAQ prompts from the pinned harness. FAQ uses `test_1`, the pinned HF revision recorded in the protocol, and accuracy only. At each selected checkpoint, `tables/faq_by_checkpoint.csv` and the complete report contain six individual accuracies, an equal-weight six-prompt mean, a text-answer mean (1/2/5/6) and a letter mean (3/4). Do not average the two group means with equal weights.

Use `bash experiments/run_track_f.sh report --plan runs/track_f/plan.json` to regenerate the complete bundle from saved artifacts, including training loss, replay, hardware/cost evidence, corpus screening, reserved test, FAQ and the fixed-prompt demo. This does not execute evaluation. `generate_report.py` remains the reusable lower-level report builder.
