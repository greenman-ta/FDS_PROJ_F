# Track F: teaching an English model Italian without forgetting English

Our Track F project for the [MiniPLE challenge](https://github.com/spindro/miniple-challenge): adapt the supplied English model (146.5M parameters, 50B training tokens) to Italian with continued pretraining. We tried three strategies to see what works, because one goal was to keep the model's English.

All runs start from the same checkpoint and train on 1.5B tokens with the same seed, schedule and evaluation. We measure loss (cross-entropy, lower is better) in Italian and English, and accuracy on English and Italian benchmarks.

## The three experiments

| Run | Data | Trained | Idea |
|---|---|---|---|
| A | 100% Italian | whole model | the simplest approach |
| B | 75% Italian, 25% English | whole model | English replay limits forgetting |
| C | as Run B | LoRA adapters only (rank 64) | LoRA learns less but forgets less |

## Run A: 100% Italian

![Run A: Italian and English loss](results/track_f/figures/run_a_loss.png)

Italian loss falls from 4.17 to 1.84; English loss jumps from 2.80 to above 4.2 right away and ends at 4.32.

| Benchmark | Original | Run A | Change (points) |
|---|---:|---:|---:|
| HellaSwag EN | .392 | .277 | -11.5 |
| PIQA EN | .680 | .561 | -11.9 |
| ARC-Easy EN | .584 | .319 | -26.5 |
| ARC-Challenge EN | .276 | .227 | -4.9 |
| HellaSwag IT | .293 | .328 | +3.5 |
| PIQA IT | .511 | .579 | +6.8 |
| ARC-Easy IT | .272 | .387 | +11.5 |
| ARC-Challenge IT | .250 | .257 | +0.7 |
| Evalita FAQ (mean of 6 prompts) | .260 | .268 | +0.8 |
| MultiBLiMP-ita | .572 | .953 | +38.1 |

## Run B: 75% Italian, 25% English

![Run B: Italian and English loss](results/track_f/figures/run_b_loss.png)

Italian loss ends at 1.88, close to Run A; English loss rises much less and ends at 3.09.

| Benchmark | Original | Run B | Change (points) |
|---|---:|---:|---:|
| HellaSwag EN | .392 | .330 | -6.2 |
| PIQA EN | .680 | .640 | -4.0 |
| ARC-Easy EN | .584 | .509 | -7.5 |
| ARC-Challenge EN | .276 | .257 | -1.9 |
| HellaSwag IT | .293 | .326 | +3.3 |
| PIQA IT | .511 | .583 | +7.2 |
| ARC-Easy IT | .272 | .386 | +11.4 |
| ARC-Challenge IT | .250 | .252 | +0.2 |
| Evalita FAQ (mean of 6 prompts) | .260 | .269 | +0.9 |
| MultiBLiMP-ita | .572 | .952 | +38.0 |

## Run C: LoRA adapters on Run B's data

![Run C: Italian and English loss](results/track_f/figures/run_c_loss.png)

Italian loss falls more slowly and ends at 2.24; English stays almost flat and ends at 2.96.

| Benchmark | Original | Run C | Change (points) |
|---|---:|---:|---:|
| HellaSwag EN | .392 | .364 | -2.8 |
| PIQA EN | .680 | .662 | -1.8 |
| ARC-Easy EN | .584 | .538 | -4.6 |
| ARC-Challenge EN | .276 | .270 | -0.6 |
| HellaSwag IT | .293 | .300 | +0.7 |
| PIQA IT | .511 | .541 | +3.0 |
| ARC-Easy IT | .272 | .308 | +3.6 |
| ARC-Challenge IT | .250 | .243 | -0.7 |
| Evalita FAQ (mean of 6 prompts) | .260 | .263 | +0.3 |
| MultiBLiMP-ita | .572 | .890 | +31.8 |

## Comparison

| Model | Italian dev loss | Italian test loss | English loss | English change |
|---|---:|---:|---:|---:|
| Original | 4.175 | 4.160 | 2.800 | |
| Run A | 1.842 | 1.854 | 4.320 | +1.520 |
| Run B | 1.878 | 1.888 | 3.090 | +0.291 |
| Run C | 2.240 | 2.244 | 2.955 | +0.156 |

<p>
<img src="results/track_f/extra/run_c_lora/plots/curve_it_ce.png" alt="Italian dev loss of the three runs" width="49%">
<img src="results/track_f/extra/run_c_lora/plots/curve_en_ce.png" alt="English loss of the three runs" width="49%">
</p>

Italian gain against English forgetting at each checkpoint (up and left is better):

![Italian gain against English forgetting](results/track_f/extra/run_c_lora/plots/it_gain_vs_en_forgetting.png)

| Benchmark | Original | Run A | Run B | Run C |
|---|---:|---:|---:|---:|
| HellaSwag EN | .392 | .277 | .330 | .364 |
| PIQA EN | .680 | .561 | .640 | .662 |
| ARC-Easy EN | .584 | .319 | .509 | .538 |
| ARC-Challenge EN | .276 | .227 | .257 | .270 |
| HellaSwag IT | .293 | .328 | .326 | .300 |
| PIQA IT | .511 | .579 | .583 | .541 |
| ARC-Easy IT | .272 | .387 | .386 | .308 |
| ARC-Challenge IT | .250 | .257 | .252 | .243 |
| Evalita FAQ (mean of 6 prompts) | .260 | .268 | .269 | .263 |
| MultiBLiMP-ita | .572 | .953 | .952 | .890 |

These are zero-shot scores at the final checkpoints. We use normalized accuracy for HellaSwag and ARC-Challenge and accuracy for the other tasks. The per-run tables show changes in percentage points calculated from the displayed scores. Interpret small differences cautiously given benchmark uncertainty and the single training seed. MultiBLiMP-ita (Italian grammar) over training:

![MultiBLiMP-ita accuracy of the three runs](results/track_f/extra/run_c_lora/plots/multiblimp_acc.png)

- A and B achieve similar Italian test losses. B retains 98.5% of A’s reduction in Italian test CE and reduces the increase in English CE by 80.9% relative to A.
- C retains English best among the adapted models. Compared with B, it reduces the increase in English CE by 46.4% and retains 84.3% of the Italian test CE reduction.
- FAQ scores stayed near chance for the original model and A, motivating the additional MultiBLiMP-ita evaluation.

## Demonstrations

Greedy continuation of "Il treno era in ritardo. Alla stazione, i passeggeri" (seed 1337, 96 tokens):

| Model | Continuation |
|---|---|
| Original | ", i passeggeri, i passeggeri, i passeggeri, i passeggeri, …" |
| Run A | "erano in attesa di una chiamata. Una donna, che aveva il volto coperto da una maschera, ha visto il treno in movimento e ha chiamato il 112. …" |
| Run B | "erano in fila per il treno. Il treno era in ritardo. I passeggeri erano in fila per il treno. …" |
| Run C | "erano in attesa di una cena. Il treno era in ritardo. Il treno era in ritardo. …" |

The original drifts into English or Spanish or repeats itself; the adapted models write grammatical Italian but repeat themselves and get facts wrong. All outputs: [A and B](results/track_f/demo/generations.json), [C](results/track_f/extra/run_c_lora/demo/generations_run_c.json).

## Conclusion: we choose Run B

Run B is the best balance: almost all of Run A's Italian (test loss 1.888 against 1.854) with a fifth of its English forgetting (+0.29 against +1.52). Compared with B, C used 92.1% fewer trainable parameters and took 12.9% less training time at the same token budget, but its Italian test CE was higher (2.244). Results are single-seed and therefore preliminary.

## Repository

- [Technical report](results/track_f/TECHNICAL_REPORT.md) and [proposal](docs/TRACK_F_PROPOSAL.md)
- Results: [results/track_f/](results/track_f/) (Run C in `extra/run_c_lora/`, MultiBLiMP-ita in `post_hoc/multiblimp_ita/`)
- Weights: release [track-f-v1](https://github.com/greenman-ta/FDS_PROJ_F/releases/tag/track-f-v1)
- Code: [experiments/](experiments/); how to run: [runbook](docs/TRACK_F_RUNBOOK.md)

Reproduce:

```bash
bash experiments/run_track_f.sh prepare --plan results/track_f/plan.json
bash experiments/run_track_f.sh pilot --plan results/track_f/plan.json
bash experiments/run_track_f.sh full --plan results/track_f/plan.json
bash experiments/run_track_f.sh report --plan results/track_f/plan.json
bash experiments/track_f/run_posthoc_multiblimp.sh --plan runs/track_f/full_plan.json
bash experiments/track_f/run_c_lora.sh --plan runs/track_f/full_plan.json --source run_b
```

Generate text with Run B:

```bash
python scripts/generate.py --checkpoint track_f_run_b_final.pt --data-dir baselines/validation --prompt 'Il treno era in ritardo. Alla stazione, i passeggeri' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
```
