# Track F: retained evidence and Run C evaluation loss

Post-run documentation update, 14 December 2026. This note records artifact availability;
it does not change the experimental declarations, evaluation protocol or saved scores.

## Confirmed loss

Cause: the Run C packaging step (`package` in `experiments/track_f/run_c_lora_job.py`
at commit `33d6f33`) archived the results folder, configurations, training logs, the
gate record, the final checkpoint and its adapters, but not the per-attempt directories
under `runs/track_f/attempts/`. The main A/B package does include its attempt
directories. On 14 December 2026, after the compute instance had been destroyed,
inspection of the downloaded `track_f_results.tar` and `track_f_run_c.tar` found no Run C
attempt directories other than the packaging attempt itself, so the files below could
no longer be recovered. The packaging code has since been fixed to archive every Run C
attempt directory; this does not change any saved result.

The following original records are not available in the retained bundles:

- Run C benchmark evaluation `evaluation.json` and `run.json` files, including
  their underlying per-example outputs where recorded;
- Run C MultiBLiMP evaluation-attempt outputs;
- Run C's standalone reserved-test result, `italian_test_loss.json`;
- the attempt logs (`stdout.log`, `spec.json`, `result.json`) of the pilot, gate,
  training, evaluation, demonstration and summary phases. The ledger snapshot still
  records each attempt's command, status, duration and cost.

The saved workflow state records `test_run_c` as completed and points to its former
instance path. That state entry is evidence of recorded completion, not a replacement
for the missing evaluation record. Aggregate results must not be presented as raw outputs.

## Retained Run C evidence

Paths in the table are relative to the repository unless an archive is named explicitly.
The archive contents below were checked locally; the archives themselves are not Git files.

| Evidence | Retained location | What remains inspectable |
|---|---|---|
| Final scores and recorded pilot-gate outcome | [summary.json](../results/track_f/extra/run_c_lora/summary.json) | Saved final IT dev/test CE, EN CE, MultiBLiMP accuracy, source run B, parameter counts and gate summary |
| Checkpoint-level development loss records | [loss_by_checkpoint.json](../results/track_f/extra/run_c_lora/tables/loss_by_checkpoint.json) | Collected IT/EN loss records and checkpoint identities |
| Benchmark aggregates | [benchmark_metrics.csv](../results/track_f/extra/run_c_lora/tables/benchmark_metrics.csv), [faq_by_checkpoint.csv](../results/track_f/extra/run_c_lora/tables/faq_by_checkpoint.csv), [multiblimp_ita.csv](../results/track_f/extra/run_c_lora/tables/multiblimp_ita.csv) | Saved scores by checkpoint, reported standard errors where available, and FAQ prompt-level aggregates |
| Training evidence | [training_evidence.json](../results/track_f/extra/run_c_lora/tables/training_evidence.json), [training_curves.csv](../results/track_f/extra/run_c_lora/tables/training_curves.csv), [training_objectives.csv](../results/track_f/extra/run_c_lora/tables/training_objectives.csv) | Training losses, monitoring, token accounting, recorded environment and timing |
| Attempt ledger | [ledger.csv](../results/track_f/extra/run_c_lora/ledger.csv) | Recorded attempts, commands, statuses and costs; original absolute paths are historical provenance |
| Generated examples | [generations_run_c.json](../results/track_f/extra/run_c_lora/demo/generations_run_c.json) | Saved fixed-prompt demonstration outputs; distinct from benchmark predictions |
| Training logs and resolved configuration | `track_f_run_c.tar`: `runs/track_f/training/run_c/` | `training.jsonl`, `execution.jsonl`, `resolved_config.json`, `resolved_protocol.json` and `checkpoints.json` |
| Pilot records | `track_f_run_c.tar`: `runs/track_f/training/pilot_c/` and `runs/track_f/run_c_gate.json` | Archived pilot training evidence and recorded gate checks |
| Final model and adapters | `track_f_run_c.tar`: `runs/track_f/training/run_c/checkpoints/tokens_001500000000.pt` and `checkpoints/adapters/tokens_001500000000.pt` | Saved merged final weights and adapter artifact; also retained in the local release-weight download |

## Limits on verification and interpretation

The retained evidence supports analysis of the reported learning curves, aggregate
benchmarks and training costs. All 60 Run C IT/EN monitoring losses in the collected
curves were matched to the archived `training.jsonl`. This checks the monitoring
curves, not the missing standalone benchmark or reserved-test evaluations.

The reported final Run C Italian test CE is **2.2442676117355345**, retained in
`summary.json`. Without the original standalone test result, its evaluation coverage,
data identity and execution metadata cannot be independently checked from that raw
record. The value is a retained summary result, not a newly reproduced measurement.

Per-example benchmark predictions cannot be re-inspected, rescored or used for new
paired analyses from the aggregate CSV files. The raw evaluation files cannot be
reconstructed from those aggregates. No replacement raw files have been manufactured,
and no new evaluation has been run to fill the gap.

Run C remains an exploratory, single-seed, single-learning-rate experiment. This
artifact loss is an additional reproducibility limitation. It does not change the
saved A/B results or the primary A/B criteria. MultiBLiMP remains post hoc for every run.
This note is not a certification of complete artifact retention for every other phase.

Any future evaluation of the retained weights would be a **new attempt**, with its
own dataset/checkpoint identities, environment, commands and results. It must not be
labelled as recovery of the original evaluation.

## Disclosure for the final report

> Run C's aggregate evaluation results, training logs, configurations and final weights
> were retained. Raw evaluation outputs, including the standalone Italian test result,
> were lost when the compute instance was destroyed. Consequently, per-example predictions
> and the original test evaluation record cannot be independently inspected. Reported
> aggregate scores are preserved; no raw outputs have been reconstructed from them.
