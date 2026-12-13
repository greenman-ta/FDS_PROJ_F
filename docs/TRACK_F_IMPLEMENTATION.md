# Track F integration: implementation and reuse

This work implements the explicitly authorized prompt on `integration`, starting from main `282dc6b`, merging evaluation `df5fdea` and training `83d0700` with `--no-ff`. The existing local evaluation edits, including `checkpoint_metadata.py`, were copied into the isolated integration worktree. No main commit/merge or remote push is part of this delivery. No GPU job, rental, installation or corpus/model download was performed during implementation.

## New files and reuse boundaries

| File | Reused interfaces and why this file is needed |
|---|---|
| `experiments/run_track_f.py` | Calls the existing preparation/training/evaluation/report jobs via a sequential, persistent phase plan. No existing component coordinates prepare/pilot/full/report, explicit decisions or workflow-wide resume. |
| `experiments/run_track_f.sh` | Selects the existing environment and invokes the Python coordinator. Thin shell entry point; no new scoring/training logic. |
| `experiments/track_f/__init__.py` | Package marker only. |
| `experiments/track_f/bootstrap.sh` | Calls the untouched `scripts/install.sh`, then installs existing `requirements-eval.txt` into the same environment. Bootstrap runs inside a ledger attempt. |
| `experiments/track_f/plan.template.json` | Explicit confirmed decisions and post-pilot fields; resolves the existing A/B trainer templates without hand-editing them. |
| `experiments/track_f/jobs.py` | Calls `experiments.prepare_datasets`, `tokenizer_stats`, `experiments.training.run` fresh/resume/validator, `experiments.run_evaluation`, `evaluate_italian_test`, `scripts/generate.py` and `scripts/download_checkpoints.py`. Adds only lifecycle coordination, pilot inspection, template resolution and packaging. `checkpoint_runner` remains useful for loss-only checkpoint sweeps; it is not substituted for the full benchmark CLI. |
| `experiments/track_f/ledger.py` | Uses subprocesses and atomic local files for workflow-level attempts, costs, retries and interruption state. Existing `track_run` continues to own each evaluation's internal status; it did not cover preparation/training/installation/package attempts. |
| `experiments/track_f/provenance.py` | Saves Git revision/diff, including untracked executable source, freezes evaluation identity and feeds the official proposal structure from the automatic ledger. These are workflow-level responsibilities, not scorer behavior. |
| `experiments/track_f/artifacts.py` | Updates the report with closed ledger rows, then appends final evidence to the package and hashes it. Reuses `sha256_file` and the bundle checksum writer; handles interrupted finalization without duplicating checkpoint payloads. |
| `experiments/training/runtime.py` | Small hardware/allocator recorder used by the existing trainer segment context. Reuses PyTorch and standard-library package/system metadata; it introduces no model, optimizer or training loop. |
| `experiments/evaluate/analysis/checkpoint_metadata.py` | Existing locally prepared integration work: one offline registry/hash/CPT-position resolver shared by summary and benchmark collectors. It uses `checkpoints.json` plus checkpoint metadata, never filename-inferred exposure. |
| `experiments/evaluate/analysis/training_evidence.py` | Consumes the trainer's `training.jsonl`, `execution.jsonl` and resolved schedule. Adds separate objective plots, segment/replay accounting and hardware evidence; held-out CE stays with `collect_training_curves`/`plot_training_curves`. |
| `experiments/evaluate/analysis/faq_summary.py` | Summarizes the existing collector rows into six original prompt values, their mean and the two fixed format means. It does not evaluate, modify or select prompts. |
| `experiments/evaluate/analysis/track_f_bundle.py` | Completes the existing `build_loss_summary`, benchmark/status collectors and `generate_track_f_report` output with corpus manifests, reserved test, demo, training evidence, known result-template fields, checkpoints and hashes. No model evaluation is performed during report regeneration. |
| `experiments/training/tests/test_runtime.py` | CPU tests of actual trainer config/LR/autocast and segment behavior; mocked CUDA allocator values check units without a GPU. |
| `experiments/tests/test_track_f_workflow.py` | Inert executors exercise phase order, skipping, retries, interruption/unknown cost, FAQ aggregation and replay accounting. |
| `experiments/tests/test_track_f_jobs.py` | Real template validation, registry/hash selection, source snapshot/contract, sequential full workflow with inert commands, existing CLI forwarding, measured pilot summary, package finalization and parameter-inventory convention. |
| `experiments/tests/test_faq_integration.py` | Reads the installed pinned harness YAML definitions and compares unchanged prompt/choice/metric fields; synthetic dataset rows exercise screening without a download. |
| `experiments/tests/test_cpu_report_integration.py` | Tiny real MiniPLE/optimizer/loader training with synthetic monitors, interruption and resume, followed by real offline collectors and report generation from explicitly synthetic benchmark data. It verifies interfaces, not scientific scores. |
| `docs/TRACK_F_PROPOSAL.md` | Exact field/section structure of `templates/PROPOSAL.md`; all fields filled or explicitly TBD, with the prespecified Italian-test/English-retention criterion disclosed. |
| `docs/TRACK_F_RUNBOOK.md` | Consolidated commands and operational semantics for Daniele, grounded in existing CLI/API signatures. |
| `docs/TRACK_F_IMPLEMENTATION.md` | This reuse map and validation/remaining-work record. |

## Existing files changed

- `experiments/training/run.py`: T1 allocator peaks at monitoring/segment boundaries (including pre-loop setup high-water marks), T2 environment/UTC segment evidence, and measured monitoring/checkpoint durations for the requested pilot summary. Existing loop, optimizer, autocast, loaders, schedule, publication and resume remain reused. T3 tests accompany these changes. T4 is resolved in `jobs.resolve_config` through the trainer's own `load_training_config`, leaving handoff templates reusable.
- `experiments/run_evaluation.py`: minimal scientific/target-coverage forwarding and optional fresh `--output-dir`. It remains the public evaluation CLI; no `experiments/evaluate/run.py` is added.
- `italian_benchmarks.py`, protocol JSON/validator, `data_screening.py`: add six FAQ configs directly from the pinned harness, fixed dataset revision, `test_1`/`acc`, and original rendered prompt/choice screening. Original English scorers and Italian prompt helpers are unchanged.
- Existing analysis/fixtures: preserve earlier accepted fixes to checkpoint identity, real experiment IDs, curve sidecar/hash, schedule annotations, gap/replay handling and COMMANDS; remove dead/duplicated report code; distinguish benchmark checkpoint positions in tables/plots; allow protocol-specific metric lists, including FAQ accuracy-only.
- `.gitignore`: keep small results versionable while excluding weights and large archives. `requirements.txt`: preserve the user's added pytest dependency. `scripts/install.sh` and `requirements-eval.txt` are reused unchanged.

## Verified locally and limits

The final verification record is appended after the complete suite. No original 50B inference, real scientific baseline, corpus preparation, GPU pilot, CPT run or full benchmark execution is claimed. Tiny CPU integration uses synthetic data/scoring and a much smaller architecture. Parameter inventory is separately checked using the real default architecture on a meta device.

Required GPU evidence: real dataset/harness access and full-suite scoring; 3090 BF16/FlashAttention/Liger compatibility; peak memory; original LR/full-vocabulary stability; throughput and monitoring/save/evaluation costs; interrupted-resume replay; feasible common milestone subset. Daniele approved the 20M pilot configuration, not an assistant-launched GPU job or allocation.

Human completion remains exactly the interpretation that logs cannot supply: meaningful failure discussion, strongest supported conclusion, next experiment, final author names/allocation details. Missing measurements stay unknown; they are not replaced with estimated results. Single seed is labelled preliminary.


Final local verification, 12 December 2026 (delivery resumed 13 December):

- `python -m pytest experiments/evaluate/tests experiments/tests -q -p no:cacheprovider`: **191 passed**. Includes relocating tiny training/evaluation evidence into another clone directory and regenerating the report without rescoring.
- `python -m unittest discover -s experiments/training/tests -p 'test_*.py' -v`: **7 passed**.
- `python -m unittest discover -s tests -p 'test_*.py' -v`: **29 passed**; download tests use synthetic mocked transfers, not release-checkpoint downloads.
- `python scripts/check_starter.py`: PASS (17 starter Python files, shell/default/guard checks).
- `python scripts/verify_artifacts.py --checkpoints none`: PASS (three frozen reference files).
- `git diff --check`, shell syntax checks and the wrapper's pilot dry-run: PASS.

Environment: the already installed local `miniple` Conda Python on macOS, CPU only, with bytecode/cache output redirected or disabled. These checks do not certify GPU timing, memory, full-corpus yield or scientific results. No main changes or remote push.

## Review corrections — 13 December 2026

The branch is now named `integration`, as explicitly requested; the `codex/` prefix was a default convention. Main and remote refs are unchanged. The review was checked against TRACKS (opening success criterion), DELIVERABLES, PROTOCOL (public development set, timing, buffers), REPORT/result templates and the proposal slide. Changes are limited to the requested reporting/runtime fixes and their necessary documentation/protocol consistency.

- Normalize the Torch/nvidia-smi UUID prefix before matching; preserve the canonical GPU-prefixed UUID and driver. Regression tested with fake CUDA properties and nvidia-smi output.
- Replace the earlier D7 no-primary-metric design with the explicitly selected strict Italian-test and English-retention criterion. Report and result.draft.json compute A success and replay usefulness, including failure conditions, without rounding comparisons. Benchmark/FAQ results remain secondary; seed 1337 remains preliminary. No existing runtime plan was found in either checkout, so only the plan template required updating.
- Fill the official result table, method/reproduction sections, existing environment/package/thread facts, correctness records and the public-development-set limitation. Attribute all matching ledger attempts (including failures) to each run, retain shared costs in the full ledger and keep unknown measurements explicit.
- Compute gaps from existing UTC segment boundaries separately from process/loop times; missing ends remain unknown. Count all 25 parameter-free buffer instances in the default FP32 model: 10,485,760 bytes, using meta tensors without allocating model weights.
- Reuse the existing report builders/ledger/evidence and model class. No new collector or scorer. `experiments/tests/test_track_f_review.py` adds synthetic checks for criteria, table costs/final FAQ/replay, environment fields, downtime, correctness evidence and buffer bytes; the existing CPU report integration checks the generated JSON and Markdown.

Review validation: full evaluation/workflow pytest suite **203 passed**; training unittest suite **8 passed**, including the UUID/driver regression. The earlier **29 starter tests** remain unchanged and were not rerun for these reporting/runtime-only edits. `git diff --check` PASS. No GPU execution, new measurements, main changes or push.
