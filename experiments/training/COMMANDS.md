# Integrated workflow

For automatic config resolution, the confirmed 20M pilot and sequential A/B execution, use [TRACK_F_RUNBOOK.md](../../docs/TRACK_F_RUNBOOK.md). The commands below remain the lower-level trainer interface. Templates retain explicit unresolved fields; the workflow fills them from the original recipe, verified checkpoint and confirmed plan before calling the same validator.

# MiniPLE continued pretraining commands

Run these commands from the repository root using the project's Python environment.
On Nipuni's Mac, replace `python` with `.venv-miniple/bin/python`.

## CPU checks

```bash
python -m experiments.training.run --help
python -m unittest discover -s experiments/training/tests -p 'test_*.py' -v
```

The suite includes checkpoint round-trip and publication-recovery tests. The
full fresh-run and interrupted-versus-continuous CPU smoke checks were run
separately on synthetic data.

## Config check

```bash
python -m experiments.training.run --validate-config "$TRAIN_CONFIG"
```

This checks the JSON structure and core budget settings. Fresh launch also
checks the configured checkpoint and training streams. The current CLI has no
standalone data-validation mode.

## Bounded pilot

After the evaluation branch is integrated, use a separate pilot configuration
with an explicit small `final_budget` and a new output directory.

```bash
python -m experiments.training.run --config "$PILOT_CONFIG" --run-dir "$PILOT_RUN_DIR"
```

Daniele runs the pilot and records throughput, storage use, and the settings
approved for the scientific runs.

## Fresh A and B

Set `A_CONFIG` and `B_CONFIG` to the approved JSON files. Use distinct new
directories for `A_RUN_DIR` and `B_RUN_DIR`.

| Setting | A | B |
| --- | ---: | ---: |
| CPT targets | 1,500,000,000 | 1,500,000,000 |
| Italian targets | 1,500,000,000 | 1,125,000,000 |
| English targets | 0 | 375,000,000 |
| `include_english` | `false` | `true` |

Both runs use seed 1337. Set `recovery_interval` to 10,000,000,
`monitoring_interval` to 50,000,000, and `permanent_interval` to 150,000,000.
Coordinate the 50M cadence with the evaluation protocol. Monitoring scores
Italian dev and frozen English. Italian dev loss selects `best.pt`.

```bash
python -m experiments.training.run --config "$A_CONFIG" --run-dir "$A_RUN_DIR"
python -m experiments.training.run --config "$B_CONFIG" --run-dir "$B_RUN_DIR"
```

## Resume

Use the original output directory of a trusted run. Resume reads that
directory's `resolved_config.json` and `checkpoints/latest.pt`.

```bash
python -m experiments.training.run --resume "$RUN_DIR"
```

The production configs require team confirmation of optimizer settings, the
learning-rate schedule, batch geometry, and the training loss objective. Test
real monitoring after integrating Edo's evaluation branch, before the GPU runs.

## Resolving the A/B templates

Copy `configs/cpt_it100.template.json` and `configs/cpt_it75_en25.template.json`
from this directory to separate resolved JSON files. Fill each null with the
verified source or corpus value, the original recipe value, or the team's
confirmed CPT setting as appropriate. Use the same common recipe in A and B.
The selected peak LRs are 0.0006 for AdamW and 0.0008 for Muon.

The current training objective is full-vocabulary next-token loss. The original
50B run initially used sampled softmax with a later full-softmax phase. If the
team approves the current CPT objective, set `training_objective` to
`full_vocabulary`.

Warmup and cooldown are measured in CPT targets. The multiplier is evaluated
at the start of each update, including partial updates. The warmup factor is
`(consumed + 1) / warmup_targets`, it is 1 in the stable phase, and in cooldown
it is `(final_budget - consumed) / cooldown_targets`. Training ends at the
budget, with no optimizer update at the zero-LR endpoint.

For a separate CPU fixture, use `cpu`, `fp32`, `sdpa`, and `chunked` as the
device, dtype, attention backend, and loss backend. Run `--validate-config` on
the resolved JSON before launch. The schema check validates settings. Launch
performs model, hash, and data checks.

## Run artifacts and timing

- `resolved_config.json` records the run settings. `resolved_protocol.json`
  archives the monitoring protocol used by the trainer.
- `training.jsonl` records actual cumulative Italian, English and total target
  counts, loss, optimizer steps and actual AdamW/Muon LRs in `lr_by_group`.
  Validation rows provide CE/PPL at the recorded token positions. Use actual
  counts for curves. `train_replay` records repeated computation after recovery.
- `checkpoints.json` maps permanent checkpoints to their actual CPT positions.
- `execution.jsonl` records process segments. Join it to `training.jsonl` by
  `segment_id`. Completed segment durations include monitoring and checkpoint
  overhead and exclude startup and downtime. An abrupt kill can leave a segment
  without an end record. Its last logged elapsed sample is a lower bound.
  These are wall-clock measurements, not GPU kernel timings or rental charges.
