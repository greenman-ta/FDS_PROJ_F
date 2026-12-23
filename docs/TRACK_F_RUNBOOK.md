# Track F: one sequential Vast workflow

This delivers code, not completed GPU results. Daniele launches it only after arranging an authorized single-GPU allocation. Work on `integration`; preserve the source revision or the automatic source snapshot. Run inside tmux/nohup from the repository root. Read [the proposal](TRACK_F_PROPOSAL.md) first.

## Commands

Create a local plan once; the template already contains the confirmed 5M warmup, 450M cooldown, full-vocabulary loss, original LR recipe and 20M pilot. The only post-pilot fields left unset are approval and the common benchmark grid.

```bash
mkdir -p runs/track_f
cp experiments/track_f/plan.template.json runs/track_f/plan.json
bash experiments/run_track_f.sh prepare --plan runs/track_f/plan.json --dry-run
bash experiments/run_track_f.sh prepare --plan runs/track_f/plan.json
bash experiments/run_track_f.sh pilot --plan runs/track_f/plan.json
```

`prepare` reuses `scripts/install.sh` if `.venv` is absent, installs the pinned evaluation requirements into that same environment, checks Python 3.12/CUDA/disk, runs CPU tests, verifies/downloads only the original 50B checkpoint, prepares the screened corpus, exports tokenizer statistics and evaluates the original baseline. The installer remains unchanged. Bootstrap is itself a ledger attempt. `minimum_free_disk_gib=100` is an explicit preflight floor, not a proof of maximum corpus/cache demand; check the actual allocation and free space. Existing incomplete corpus preparation stops for inspection rather than overwriting evidence.

`pilot` resolves the A template automatically and validates it using the trainer. The 20M budget has 66,667 warmup and 6M cooldown targets. It deliberately interrupts after the first recovery and a later logged update, resumes from `latest.pt`, checks replay/segments, evaluates the final pilot checkpoint, and writes `runs/track_f/pilot_summary.json`. Final monitoring occurs at the pilot endpoint, even though its budget is below the 50M periodic monitoring interval. Estimates are extrapolations, not measured full-run GPU hours. Compare memory, monitoring/save/full-evaluation times, checkpoint size and estimated loop hours with the remaining allocation.

After reviewing the pilot, edit the existing plan: set `pilot_approved` to `true` and `benchmark_milestones` to the chosen common ascending subset of the 150M grid, including 1.5B. Example for all ten:

```json
{
  "pilot_approved": true,
  "benchmark_milestones": [150000000, 300000000, 450000000, 600000000, 750000000,
                           900000000, 1050000000, 1200000000, 1350000000, 1500000000]
}
```

These are two fields to edit in the plan, not a replacement for the complete plan file. Then:

```bash
bash experiments/run_track_f.sh full --plan runs/track_f/plan.json --dry-run
bash experiments/run_track_f.sh full --plan runs/track_f/plan.json
```

The script trains A, evaluates all selected A milestones, trains B, evaluates the same B milestones, runs the reserved IT test on original/final A/final B, generates fixed greedy demos, collects reports and packages results. A and B independently start from the original 50B weights; pilot/A weights are never the initialization for B. No benchmark process runs beside training. The plan is frozen when full starts. A full workflow requires a completed baseline and pilot; changing choices after scientific training starts requires a separately identified experiment.

## Resume and evidence

Rerun the same command after an interruption. Completed phases are skipped, evaluation retries use fresh attempt directories, existing training uses only `--resume`, and a started training directory without recovery is never silently restarted. Training errors get at most three automatic resume attempts after the initial attempt. Other failures stop with logs preserved. A workspace lock prevents two workflows from sharing the same run state. A machine kill can leave a `started` ledger row: on recovery it becomes `interrupted`, with duration/cost unknown rather than billing offline downtime as measured compute.

`runs/track_f/ledger.csv` has one row per attempt, exact command, code identity/source snapshot, plan hash, timestamps, status, costs, logical target position and replay. Logical cumulative target positions must not be summed across resumed attempts. Process-level allocated-GPU hours include CPU preparation while the GPU is reserved; training-loop segment seconds are nested diagnostics and must not be added again. Unknown durations are explicit. Final archive/checksum serialization overhead is disclosed outside the package-job timer. Empty CUDA peak fields on CPU mean not recorded, not zero GPU memory.

A/B `resolved_config.json`, `execution.jsonl`, `training.jsonl`, registries, source snapshots, per-attempt plans and raw evaluations live under `runs/track_f/`. Resolved configs preserve original optimizer grouping: WD 0.1 on Muon matrices, zero WD on the original AdamW auxiliary group. The new stage uses full-vocabulary loss throughout; the original sampled-softmax curriculum is not silently claimed as reused. Benchmarks preserve the official harness seeds (0/1234/1234/1234), distinct from training/demo seed 1337.

## Results and download

The fixed results directory is printed at every mode's start and end: `results/track_f/`. It includes `README.md`, `PROPOSAL.md`, `TECHNICAL_REPORT.md`, `result.draft.json`, `plan.json`, `ledger.csv`, `tables/`, `plots/`, `demo/generations.json`, `checkpoints.md`, and `SHA256SUMS`. Small submission assets are versionable; model weights and archives are ignored by Git.

```bash
bash experiments/run_track_f.sh report --plan runs/track_f/plan.json
```

`report` regenerates from saved evidence without scoring, training, downloads or GPU setup. Keep/copy the raw work directory for regeneration. The package preserves its `runs/track_f` layout; report generation resolves archived work paths against the current work directory, so unpacking into another clone does not require editing raw evidence. Use the same source revision (or the saved source snapshot) and the existing evaluation environment. Original absolute paths in raw logs are preserved as provenance; moving a run does not authorize resuming training with changed data paths.

The full workflow writes `runs/track_f/package/track_f_results.tar` plus `.sha256`, containing reports, logs, configuration/source snapshots, data manifests and final/best A/B checkpoints. Intermediate checkpoints remain on the instance; their hashes and raw scores are preserved. The original weights can be redownloaded and verified. Copy the package and checksum before destroying the Vast instance, replacing connection details with those shown by Vast:

```bash
scp -P SSH_PORT USER@HOST:/ABSOLUTE/REPO/runs/track_f/package/track_f_results.tar ./
scp -P SSH_PORT USER@HOST:/ABSOLUTE/REPO/runs/track_f/package/track_f_results.tar.sha256 ./
shasum -a 256 -c track_f_results.tar.sha256
```

The archive is uncompressed so it can include the final closed ledger snapshot without rebuilding all checkpoint payloads. An interrupted finalization can safely restore its payload boundary and regenerate the trailing snapshot. Report regeneration does not overwrite the already exported full-run archive; preserve or separately rebuild a new package if manually edited interpretation must be included.

## FAQ interpretation

`tables/faq_by_checkpoint.csv` contains P1–P6, the equal-weight mean of all six, text-answer mean P1/P2/P5/P6 and letter mean P3/P4 for each checkpoint SHA and actual CPT position. Overall mean = `(4 * text_mean + 2 * letter_mean) / 6`. All six unchanged original prompts are evaluated on `test_1`; these are correlated variants of the same examples, not six independent test sets. The split between formats is descriptive and fixed before observing results. Do not select only the best prompt, average FAQ with unrelated tasks, or infer uncertainty of the aggregate by treating prompts as independent samples.

FAQ uses harness commit `d6de81643928d653435c431bae19945d41d32520` and dataset revision `c78458ff3e660c06db8175550183cbe3febc39ae`. The public [dataset card](https://huggingface.co/datasets/evalitahf/faq) declares CC-BY-NC-SA-4.0; the API reported no access gate when checked on 12 December 2026. Preserve attribution and original task definitions. Four translated IT benchmarks and four original EN benchmarks remain in the suite.

## Validation and remaining work

```bash
python -m pytest experiments/evaluate/tests experiments/tests -q
python -m unittest discover -s experiments/training/tests -p 'test_*.py' -v
python scripts/check_starter.py
python scripts/verify_artifacts.py --checkpoints none
```

CPU integration uses a small real model and optimizer with synthetic monitor/benchmark outputs; it verifies plumbing, not scientific scores or CUDA performance. The real pilot must verify the 3090 environment, memory, full-vocabulary loss kernels, real corpus/task access, baseline scoring and resume behavior. Corpus preparation, baseline, pilot, A/B and final evaluations have not been run by implementing this workflow. The final interpretation, at least one meaningful failure, next experiment, any genuinely unlogged submission fields remain human work.

## Primary criterion fixed before results

The full-vocabulary IT reserved-test CE is primary; frozen EN L2 CE measures retention. A succeeds iff its final IT-test CE is strictly lower than the original. Replay is useful iff B's EN CE increase from the original is strictly lower than A's and B's IT-test CE is strictly lower than the original. Equality fails. The report computes these comparisons without rounding and labels them preliminary (seed 1337). FAQ and all other benchmarks remain secondary; no extra significance or numerical margin is claimed.

EN frozen L2 is a public development set. The IT test is document-disjoint and reserved by the group, evaluated only at the end; the instructor has not supplied a hidden test. Label conclusions development-set results. The report separates run-attributed GPU-hours, recorded process wall time and gaps between training segments, and retains missing timings as unknown.
