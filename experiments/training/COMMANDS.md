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
