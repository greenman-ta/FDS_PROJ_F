# Track F post-hoc analysis: MultiBLiMP-ita curves

Status: **post hoc, exploratory**. Declared on 2026-12-13, after the Run A results and the
Evalita FAQ diagnostic were seen and before any MultiBLiMP result existed. Nothing here changes
`docs/PROTOCOL.md`, the primary criterion, the pre-registered native task (Evalita FAQ, six
prompts) or the packaged `results/track_f/` bundle.

## Why

At 146M parameters, Evalita FAQ stays near chance for both the original model and Run A. The
recorded diagnostic shows the score is dominated by surface heuristics: the text prompts pick
the shortest answer for most questions, and the letter prompts pick "A" for almost every
question. Since FAQ cannot show whether continued pretraining improved Italian, we add one
**native** Italian benchmark that small models can solve.

MultiBLiMP 1.0 (Jumelet, Weissweiler, Nivre and Bisazza, *TACL* 14, 2026,
<https://aclanthology.org/2026.tacl-1.10>, arXiv:2504.02768) is a set of linguistic minimal
pairs built automatically from Universal Dependencies and UniMorph. Each pair differs only in an
agreement feature. It is not translated from English and needs no prompt format: the model
passes an item when it assigns a higher log-likelihood to the grammatical sentence. Chance is 0.5.

## Specification (frozen before running)

The machine-readable copy is `experiments/evaluate/configs/posthoc_multiblimp.json`. The job
checks that the harness YAML matches it before evaluating.

| Item | Value |
|---|---|
| Harness | lm-evaluation-harness `d6de81643928d653435c431bae19945d41d32520` (the course pin) |
| Task | `multiblimp_ita` (`lm_eval/tasks/multiblimp/multiblimp_ita.yaml`, unchanged) |
| Dataset | `jumelet/multiblimp`, config `ita`, split `train`, revision `de923efa8d2483d6b13364ee68e65308e990a991` |
| Scoring | zero-shot, empty context, `sen` vs `wrong_sen`; primary `acc`, secondary `acc_norm` |
| Chance | 0.5 |
| Model adapter | `scripts.evaluate.MiniPLEHarness`, batch size 8, same seeds as the Italian benchmarks |
| Checkpoints | the original 50B model, then every permanent benchmark milestone of Run A and Run B from `full_plan.json`, selected and hash-checked through each run's checkpoint registry |

## Reporting rules

- Report every checkpoint of both runs with its standard error. Do not select checkpoints.
- Compare A and B at the same CPT positions. The original model is the shared 0-token point.
- Label every table and figure as post hoc and exploratory. Do not use it to claim the primary
  criterion or to replace the FAQ result. FAQ is reported as pre-registered, with its diagnostic.
- Read MultiBLiMP as a measure of Italian agreement knowledge, not of task ability.

## How to run

The script runs after `run_track_f.sh full` and does not modify it. It waits for the workflow
lock, refuses to start unless the `package` phase completed, and refuses a plan that differs from
`runs/track_f/full_plan.json`. Every evaluation is an attempt in the same ledger
(`mode = posthoc_multiblimp`), so the GPU time is recorded automatically. Completed phases are
skipped on restart.

```bash
bash experiments/track_f/run_posthoc_multiblimp.sh --plan runs/track_f/full_plan.json --dry-run
bash experiments/track_f/run_posthoc_multiblimp.sh --plan runs/track_f/full_plan.json
```

Results: `results/track_f/post_hoc/multiblimp_ita/`

- `summary.json`: accuracy per checkpoint, final minus original for A and B
- `multiblimp_ita.csv`: rows from `collect_benchmarks`, with CPT positions from the registries
- `curve_acc.png`, `curve_acc_norm.png`: curves for A and B against CPT targets
- `bars/`: the standard benchmark bar charts
- `evaluations/`: the raw evaluation JSON of every checkpoint
- `ledger.csv`: ledger snapshot including the post-hoc attempts
- this declaration, the frozen config, and `SHA256SUMS`
