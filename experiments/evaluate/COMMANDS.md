# Track F — Evaluation & Analysis Commands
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

The current public CLI does **not** expose explicit Italian test selection or configurable Italian loss coverage.
See `CLI_INTEGRATION.md` for the required integration changes.
Do not modify `experiments/run_evaluation.py` within the evaluation collaborator's scope.

## 4. Scientific evaluation — NOT EXECUTED
After the required CLI integration, Daniele should run the baseline and selected A/B checkpoints using the frozen scientific protocol.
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
  --summary OUTPUT_DIR/loss_summary.json \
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
  --summary OUTPUT_DIR/loss_summary.json \
  --benchmark-csv OUTPUT_DIR/benchmark_metrics.csv \
  --tokenizer-json OUTPUT_DIR/tokenizer/tokenizer_stats.json \
  --output OUTPUT_DIR/final_report
```

This creates:

- `REPORT.md`, following `templates/REPORT.md`.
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
print("English reference targets:", protocol["en_validation_targets"])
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
  --summary OUTPUT_DIR/loss_summary.json \
  --benchmark-csv OUTPUT_DIR/benchmark_metrics.csv \
  --tokenizer-json OUTPUT_DIR/tokenizer/tokenizer_stats.json \
  --tokenizer-provenance-json OUTPUT_DIR/tokenizer/tokenizer_provenance.json \
  --status-csv OUTPUT_DIR/evaluation_status.csv \
  --output OUTPUT_DIR/final_report
```
The output includes:
- `REPORT.md` containing CE/PPL, benchmark results, sample counts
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