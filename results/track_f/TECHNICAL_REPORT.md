# Track F — Italian Continued Pretraining

## Question and claim

Compare the original MiniPLE checkpoint with continued pretraining Run A (100% Italian) and Run B (75% Italian / 25% English).

Two later additions are reported separately and do not enter the primary A/B verdict: a post-hoc MultiBLiMP-ita evaluation of every checkpoint, and an exploratory Run C (LoRA adapters on Run B's configuration).

Primary and replay criteria are calculated below from saved final measurements; see Interpretation for the discussion.

## Primary criterion

Prespecified comparisons; seed 1337, preliminary point-estimate results. Equality does not meet a strict improvement criterion.

| Checkpoint | IT reserved-test CE | EN frozen CE | EN change from original |
|---|---:|---:|---:|
| Original | 4.1600 | 2.7995 | 0.0000 |
| A | 1.8536 | 4.3196 | +1.5201 |
| B | 1.8882 | 3.0903 | +0.2908 |

A succeeds: **yes**; IT(A) < IT(original).
Replay is useful: **yes**; delta_EN(B) < delta_EN(A) AND IT(B) < IT(original).
B loses less English than A: **yes**. B improves Italian over the original: **yes**.
Replay hypothesis rejected under this criterion: **no**.
All benchmarks, including FAQ, are descriptive secondary outcomes. No statistical significance or multi-seed robustness is inferred.

## Method

Both CPT conditions independently initialize the supplied 50B weights with fresh optimizer/schedule state. A uses IT-only targets; B uses IT75/EN25 at equal total budget. Architecture and tokenizer remain fixed.

| Run | Objective | AdamW / Muon peak LR | Muon WD / AdamW WD | Warmup / cooldown targets | Update cap / microbatch | Precision |
|---|---|---|---|---|---|---|
| run_a | full_vocabulary | 0.0006 / 0.0008 | 0.1 / 0 (original helper groups) | 5000000 / 450000000 | 163840 / 20 | FP32 master + bf16 compute |
| run_b | full_vocabulary | 0.0006 / 0.0008 | 0.1 / 0 (original helper groups) | 5000000 / 450000000 | 163840 / 20 | FP32 master + bf16 compute |

Peak learning rates are the original ones; the loss is the full-vocabulary loss throughout. Italian dev (2M targets) and English frozen CE are monitored every 50M targets, and permanent checkpoints are saved every 150M. The reserved Italian test (5M targets) is evaluated once, on the original and the final A and B. Benchmarks are zero-shot with the original prompts. Context 2048, vocabulary 32,768, 146,496,016 parameters.

## Reproduction

From the repository root with the archived plan and evidence:

```bash
bash experiments/run_track_f.sh prepare --plan results/track_f/plan.json
bash experiments/run_track_f.sh pilot --plan results/track_f/plan.json
bash experiments/run_track_f.sh full --plan results/track_f/plan.json
bash experiments/run_track_f.sh report --plan results/track_f/plan.json
```

Resume by rerunning the same mode/plan command. Completed phases are skipped; existing training uses its recovery checkpoint. Full requires the completed pilot and approved common benchmark grid.

Later additions, run after `full` on the same plan:

```bash
bash experiments/track_f/run_posthoc_multiblimp.sh --plan runs/track_f/full_plan.json
bash experiments/track_f/run_c_lora.sh --plan runs/track_f/full_plan.json --source run_b
```

Every executed command, with its code revision and source snapshot, is in [ledger.csv](ledger.csv). The fixed demonstrations use greedy decoding, seed 1337, 96 new tokens and the three prompts in [plan.json](plan.json), for example:

```bash
python scripts/generate.py --checkpoint track_f_run_b_final.pt --data-dir baselines/validation --prompt 'Il treno era in ritardo. Alla stazione, i passeggeri' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
```

Correctness checks: the preflight CPU test suites completed ([log](checks/preflight_22202657f6fc4e258da77cb683a775a0.log)) and the pilot passed an interruption and resume test.

## Results

### CE/PPL comparison

| Checkpoint | IT CE | EN CE | IT PPL | EN PPL | Delta IT CE | Delta EN CE |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4.1749 | 2.7995 | 65.0343 | 16.4362 | +0.0000 | +0.0000 |
| run_a | 1.8422 | 4.3196 | 6.3102 | 75.1608 | -2.3327 | +1.5201 |
| run_b | 1.8776 | 3.0903 | 6.5376 | 21.9830 | -2.2973 | +0.2908 |

Italian and English CE/PPL are reported separately. Do not interpret their absolute per-token values as directly comparable language performance.

## Benchmark results

Final checkpoints, zero-shot, original prompts and metrics. Run C is the exploratory addition described below. Values for every checkpoint, with standard errors: [tables/benchmark_metrics.csv](tables/benchmark_metrics.csv); curves: [benchmark_plots/](benchmark_plots/).

| Benchmark | Original | A | B | C |
|---|---:|---:|---:|---:|
| HellaSwag EN (acc_norm) | 0.392 | 0.277 | 0.330 | 0.364 |
| PIQA EN (acc) | 0.680 | 0.561 | 0.640 | 0.662 |
| ARC-Easy EN (acc) | 0.584 | 0.319 | 0.509 | 0.538 |
| ARC-Challenge EN (acc_norm) | 0.276 | 0.227 | 0.257 | 0.270 |
| HellaSwag IT (acc_norm) | 0.293 | 0.328 | 0.326 | 0.300 |
| PIQA IT (acc) | 0.511 | 0.579 | 0.583 | 0.541 |
| ARC-Easy IT (acc) | 0.272 | 0.387 | 0.386 | 0.308 |
| ARC-Challenge IT (acc_norm) | 0.250 | 0.257 | 0.252 | 0.243 |
| FAQ IT, mean of six prompts (acc) | 0.260 | 0.268 | 0.269 | 0.263 |

## Evaluation execution status

All 22 benchmark evaluations (original, pilot and ten checkpoints each for A and B) and the three reserved-test evaluations completed with full coverage: [tables/evaluation_status.csv](tables/evaluation_status.csv).

## Tokenizer statistics

Original fixed nanochat tokenizer (32,768 vocabulary entries).
Italian dev and English frozen reference only.

| Metric | IT dev | EN reference |
|---|---:|---:|
| Documents | 1862 | 5809 |
| Characters | 5425207 | 23211607 |
| UTF-8 bytes | 5488221 | 23322809 |
| Text tokens | 2001537 | 4996190 |
| Tokens per character | 0.3689 | 0.2152 |
| Tokens per byte | 0.3647 | 0.2142 |
| Characters per token | 2.7105 | 4.6459 |
| Word fertility | 2.4504 | 1.6827 |
| Fraction over 2048 tokens | 0.1235 | 0.0692 |
| Round-trip failures | 0 | 0 |

## Data and resources

The statistics above use every document of the Italian dev split and of the English frozen reference, with the original course tokenizer. Corpus sources and screening are summarised under Recorded experiment evidence.

| Configuration | Consumed targets | IT dev CE | IT test CE | EN CE | FAQ mean | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 4.1749 | 4.1600 | 2.7995 | 0.260 | n/a |
| A: IT 100% | 1,500,000,000 | 1.8422 | 1.8536 | 4.3196 | 0.268 | 19.2 |
| B: IT 75% / EN 25% | 1,500,000,000 | 1.8776 | 1.8882 | 3.0903 | 0.269 | 19.2 |

Both runs continue from the original checkpoint, which inherits 49,999,872,000 pretraining targets.

## Post-hoc analysis: MultiBLiMP-ita

Added after the A/B results showed the native FAQ benchmark at chance for every model (see the failure case below). MultiBLiMP 1.0 (Jumelet et al., TACL 2026) compares grammatical and ungrammatical minimal pairs by log-probability, so it needs no prompt format; chance is 0.5 and the Italian set has 2,999 pairs. It is descriptive and does not change the primary criteria. Setup, curves and raw outputs: [post_hoc/multiblimp_ita/](post_hoc/multiblimp_ita/).

| Model | 150M | 300M | 450M | 600M | 750M | 900M | 1050M | 1200M | 1350M | 1500M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: IT 100% | 0.9090 | 0.9213 | 0.9343 | 0.9350 | 0.9330 | 0.9430 | 0.9426 | 0.9450 | 0.9507 | 0.9530 |
| B: IT 75% / EN 25% | 0.8876 | 0.9170 | 0.9240 | 0.9230 | 0.9306 | 0.9316 | 0.9326 | 0.9423 | 0.9496 | 0.9517 |
| C: LoRA on B's configuration (exploratory) | 0.8226 | 0.8483 | 0.8620 | 0.8663 | 0.8736 | 0.8633 | 0.8693 | 0.8866 | 0.8880 | 0.8896 |

Accuracy by CPT targets. The original model scores 0.572; standard errors are below 0.01.

## Exploratory Run C: LoRA on Run B's configuration

Motivation: A forgets English heavily and B's replay reduces but does not remove the forgetting, consistent with Ibrahim et al. 2024 (TMLR, arXiv:2403.08763). Biderman et al. 2024 ("LoRA Learns Less and Forgets Less", TMLR) report that in continued pretraining LoRA learns the new domain less than full training but better preserves the source domain. Run C tests whether this holds here.

- **Same as B:** data and mixture, 1.5B targets, seed, schedule and Muon learning rate (8e-4).
- **Different from B:** the base model is frozen and only LoRA adapters train (Hu et al. 2021): rank 64, alpha 128, on the attention and MLP projections of every block.
- **Parameters:** 11.5M trainable, 158.0M in total during training (inside the ±10% size band), 146.5M after merging the adapters.
- **Checks:** a 20M-target pilot passed resume, finite-loss, Italian-improvement and merge-equivalence checks before the full run.

| Model | IT dev CE | EN CE | IT test CE | MultiBLiMP-ita |
|---|---:|---:|---:|---:|
| Original 50B | 4.1749 | 2.7995 | 4.1600 | 0.5722 |
| A: IT 100%, full | 1.8422 | 4.3196 | 1.8536 | 0.9530 |
| B: IT 75% / EN 25%, full | 1.8776 | 3.0903 | 1.8882 | 0.9517 |
| C: as B, LoRA r64 | 2.2397 | 2.9553 | 2.2443 | 0.8896 |

Benchmarks for C are in the Benchmark results table above. Curves, tables and the Run C report: [extra/run_c_lora/](extra/run_c_lora/).

## Interpretation

Single seed 1337, so every statement below is preliminary. Benchmark differences within about two standard errors are treated as noise.

**Primary criteria.** Both prespecified comparisons hold. A improves the reserved Italian test CE from 4.160 to 1.854. Replay is useful: B's English CE increase (+0.291) is far smaller than A's (+1.520), and B still improves the Italian test CE to 1.888. Replay costs little Italian at this budget: +0.035 nats on the test set for 25% fewer Italian targets.

**Italian adaptation.** Italian CE falls by about 2.3 nats for both full runs, most of it in the first 150M targets, with a further drop during the cooldown (A's dev CE 1.97 → 1.84 after 1050M). The translated benchmarks improve less than the CE suggests: HellaSwag-it +3.5 / +3.2 points (A / B), PIQA-it +6.8 / +7.2, ARC-Easy-it +11.5 / +11.3, while ARC-Challenge-it stays at chance. MultiBLiMP-ita shows the clearest change: minimal-pair accuracy goes from 0.57 to 0.89–0.91 after only 150M targets and to 0.95 at the end, so the model acquires Italian morphosyntax early. Greedy demonstrations agree: the original drifts into English or Spanish or repeats the prompt, while every adapted model writes fluent, grammatical Italian.

**English forgetting.** Forgetting happens almost entirely at the start, when the learning rate is re-warmed to its peak: at 150M targets the English CE is already 4.42 for A (+1.62) and 3.31 for B (+0.51). It then plateaus and partly recovers during the cooldown (A 4.69 → 4.32, B 3.28 → 3.09). On the original English benchmarks A loses 11.5 points on HellaSwag, 11.8 on PIQA and 26.5 on ARC-Easy; B loses 6.3, 4.0 and 7.5. This matches the continued-pretraining picture in Ibrahim et al. 2024 (arXiv:2403.08763): re-warming causes early forgetting and replay of the original distribution reduces it without removing it. Knowledge transfer across languages is partial: A scores higher on ARC-Easy in Italian (0.387) than in English (0.319) but stays far below the original model in English (0.584).

**Run C (exploratory).** LoRA gives a different point on the trade-off between Italian gain and English forgetting, as Biderman et al. 2024 report for continued pretraining: C obtains 84% of B's Italian test-CE gain (−1.916 against −2.272) with 54% of B's English CE increase (+0.156 against +0.291), and its English CE stays almost flat after 150M targets. At similar Italian dev CE, C keeps much more English than B: B at 150M targets has IT dev CE 2.213 and EN CE 3.310, while C at 1.5B has 2.240 and 2.955. On the benchmarks the Italian cost is larger than the CE suggests: C gains only 0.7 points on HellaSwag-it, 3.0 on PIQA-it and 3.6 on ARC-Easy-it, and reaches 0.890 on MultiBLiMP-ita against 0.952 for B, while its English losses stay small (HellaSwag −2.8, PIQA −1.7, ARC-Easy −4.6 points). These observations are limited to one learning rate, one rank and one seed.

**Failure case: the native FAQ benchmark does not detect adaptation.** Evalita-LLM FAQ (Magnini et al. 2025, arXiv:2502.02289) is the only native Italian task in the suite, and every model scores at chance: the six-prompt mean is 0.260 for the original and 0.268 / 0.269 / 0.263 for A / B / C, within one standard error (about 0.022 per prompt). A post-hoc look at the saved samples of the original and of A explains why. In the four text-answer prompts the official unnormalised `acc` favours the shortest option, which the models choose in 87–92% of questions; always choosing the shortest option scores 0.247. In the two letter prompts the models answer "A" almost always, so the score equals the share of questions whose correct answer is A (0.257). Length-normalised scoring would give 36–44%, but this is a diagnostic only: the protocol fixes the official metric and it is not substituted. The result is plausible at this scale, since Evalita-LLM reports averages of 28.8–50.6% over the six prompts for 7–9B models. At 146M parameters the official FAQ formulation measures answer-length and answer-position biases rather than Italian ability, which motivated the post-hoc MultiBLiMP-ita evaluation. A second, smaller failure is visible in the fixed greedy demonstrations: all models fall into repetition loops within 96 tokens and state wrong facts (A: water becomes gas "quando si raffredda"), so fluency improves without reliable content.

**Next experiment.** Tune the learning rate for the LoRA adapters before drawing conclusions about LoRA. Qu, Huang and Horváth (ICML 2026, arXiv:2605.10468) show that LoRA trained with Muon works but needs its own learning rate, and Liu, Wang and Zhang 2026 (arXiv:2605.06654) show that single-learning-rate comparisons between LoRA and full training can reverse. A short sweep of the adapter learning rate on 150M-target pilots, followed by one full run at the best value, would separate a learning-rate effect from a capacity limit. With more budget, repeating A and B with seeds 1338 and 1339 would turn the A/B comparison from a single-seed observation into an estimate with spread.

## Cost and limitations

EN frozen L2 is the public development set. The Italian test is a document-disjoint split reserved by the team and evaluated only in the final stage, once per original/final A/final B checkpoint, without tuning on its results. No instructor-held-out test set was supplied; conclusions are labelled development-set results.

**Compute.** All attempts, including the failed preparation attempt, the pilots, the post-hoc evaluation and Run C, used 23.43 allocated GPU-hours on one RTX 3090 (ledger: [extra/run_c_lora/ledger.csv](extra/run_c_lora/ledger.csv)).

**Additional limitations.**

- MultiBLiMP-ita is post hoc; Run C is exploratory, with one seed, one learning rate and one rank.
- Run C's raw evaluation files were lost with the compute instance; its scores come from the saved summary and tables ([details](../../docs/TRACK_F_EVIDENCE_AVAILABILITY.md)).
- Intermediate checkpoints and prepared token files were not kept; their hashes and scores are in this folder.
- 32 Italian benchmark requests exceed the 2048-token context and are truncated, identically for every model.

## Artifact index and references

Paths are relative to `results/track_f/`; `/workspace/FDS_PROJ_F/...` paths refer to the training machine.

- CE/PPL CSV: [loss_comparison.csv](loss_comparison.csv)
- Benchmark CSV: [tables/benchmark_metrics.csv](tables/benchmark_metrics.csv); FAQ by prompt: [tables/faq_by_checkpoint.csv](tables/faq_by_checkpoint.csv)
- Reserved Italian test: [tables/italian_test.json](tables/italian_test.json)
- Training curves and objectives: [tables/training_curves.csv](tables/training_curves.csv), [tables/training_objectives.csv](tables/training_objectives.csv), [plots/](plots/)
- Corpus, filtering and tokenizer evidence: [tables/corpus_evidence.json](tables/corpus_evidence.json); tokenizer statistics in `track_f_results.tar` at `runs/track_f/attempts/tokenizer_ed4f3207112b4c5997bc88633f63535e/tokenizer/tokenizer_stats.json`
- Evaluation protocol: `experiments/evaluate/configs/evaluation_protocol.json` (repository root)
- Attempt ledger: [ledger.csv](ledger.csv) (A/B workflow) and [extra/run_c_lora/ledger.csv](extra/run_c_lora/ledger.csv) (final, all workflows)
- Post-hoc MultiBLiMP-ita: [post_hoc/multiblimp_ita/](post_hoc/multiblimp_ita/); exploratory Run C: [extra/run_c_lora/](extra/run_c_lora/)
- Model weights: GitHub release `track-f-v1` (final checkpoints of A, B and C, plus the C adapters, with their SHA256 sums). All runs start from the course checkpoint `miniple-50b.pt` (v1.1.0, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`). Loading: [checkpoints.md](checkpoints.md); generation: the commands in Reproduction.
- Raw logs and evaluation outputs: `track_f_results.tar` and `track_f_run_c.tar`, kept outside Git.


## Recorded experiment evidence

### Corpus and filtering

| | Italian | English replay |
|---|---|---|
| Source | FineWeb2-HQ `ita_Latn`, revision `c0c06e9` | Ultra-FineWeb L2, revision `02c8564` |
| Splits (targets) | train 1.5B, dev 2M, test 5M, document-disjoint | train 375M |
| Near duplicates of held-out text (MinHash, word 5-grams, Jaccard ≥ 0.8) | 18 of 1,302,185 train documents removed | 694 of 446,201 train documents removed |
| Benchmark overlap (13-word sequences) | all four Italian benchmarks and the six FAQ prompts screened | not applied |
| Exact overlap between splits | none | none |

Run A uses 1.5B Italian targets; Run B uses 1.125B Italian and 375M English targets. Full manifests: [tables/corpus_evidence.json](tables/corpus_evidence.json).

### Reserved Italian test (separate from dev)

| Checkpoint | CE | Perplexity | Evaluated targets |
|---|---:|---:|---:|
| baseline | 4.159958 | 64.068805 | 5000000 |
| run_a | 1.853592 | 6.382705 | 5000000 |
| run_b | 1.888233 | 6.607680 | 5000000 |

### Monitoring coverage

Both runs have complete monitoring (Italian dev and English CE every 50M targets) up to 1.5B targets.

### Validation and training objectives

![it_loss_vs_cpt_tokens](plots/it_loss_vs_cpt_tokens.png)
![it_perplexity_vs_cpt_tokens](plots/it_perplexity_vs_cpt_tokens.png)
![en_loss_vs_cpt_tokens](plots/en_loss_vs_cpt_tokens.png)
![en_perplexity_vs_cpt_tokens](plots/en_perplexity_vs_cpt_tokens.png)
![training_objectives](plots/training_objectives.png)

Training objectives and held-out CE are distinct. Replay is retained in the CSV and costs, but is not plotted as an independent scientific trajectory.

### Fixed-prompt demonstration

**baseline — La mattina, prima di uscire di casa, Maria**

```text
 della vida, 2014
The title of this painting is a reference to the Italian word for “magic”: mattina. The word is derived from the Latin word for “magic” and is used to describe something that is magical or supernatural. The painting is a representation of the magic of the Italian countryside, and the use of the word mattina is a nod to the Italian countryside.
The painting is a representation of the magic of the Italian countryside
```

**baseline — L'acqua passa dallo stato liquido a quello gassoso quando**

```text
 una paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de la paso de
```

**baseline — Il treno era in ritardo. Alla stazione, i passeggeri**

```text
, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passeggeri, i passegg
```

**run_a — La mattina, prima di uscire di casa, Maria**

```text
 ha chiesto aiuto ai suoi amici. Quando ha visto che i suoi amici erano in una stanza, ha iniziato a chiamare i suoi amici. Quando ha visto che i suoi amici erano in una stanza, ha iniziato a chiamare i suoi amici. Quando ha vist
```

**run_a — L'acqua passa dallo stato liquido a quello gassoso quando**

```text
 si raffredda. La temperatura dell'acqua è di 100 ° C. La temperatura dell'acqua è di 100 ° C. La temperatura dell'acqua è di 100 ° C. La temperatura dell'acqua è di 100 ° C. La temperatura dell'acqua è di 
```

**run_a — Il treno era in ritardo. Alla stazione, i passeggeri**

```text
 erano in attesa di una chiamata. Una donna, che aveva il volto coperto da una maschera, ha visto il treno in movimento e ha chiamato il 112. La donna, che aveva il volto coperto da una maschera, ha visto il treno in movimento e ha chiamato
```

**run_b — La mattina, prima di uscire di casa, Maria**

```text
 si svegliò e si mise a piangere. Il suo cuore batteva forte, ma non riusciva a capire cosa stesse succedendo. Non riusciva a capire cosa stesse succedendo. Non riusciva a capire cosa stesse succedendo. Non riusciva a capire cosa stesse succ
```

**run_b — L'acqua passa dallo stato liquido a quello gassoso quando**

```text
 il suo volume è maggiore di quello del suo volume. Il volume di un liquido è la somma del volume del suo volume e della sua pressione. Il volume di una sostanza è la somma del volume del suo volume e della pressione. Il volume di una sostanza è la somma del volume del suo volume e della press
```

**run_b — Il treno era in ritardo. Alla stazione, i passeggeri**

```text
 erano in fila per il treno. Il treno era in ritardo. I passeggeri erano in fila per il treno. Il treno era in ritardo. I passeggeri erano in fila per il treno. Il treno era in ritardo. I passeggeri erano in fila per il treno. Il tren
```

Failure case and interpretation: see [Interpretation](#interpretation). Numerical criteria remain preliminary.

### Evalita-LLM FAQ by checkpoint and answer format

Prompts 1, 2, 5, 6 score complete text answers (cloze/text-answer group); prompts 3, 4 score answer letters. All original prompts are unchanged. The overall mean weights each of the six prompts equally, not each group equally. These are correlated prompt variants on the same examples, not independent samples.

| Model (final checkpoint) | P1 | P2 | P3 | P4 | P5 | P6 | All six | Text answers | Letters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.259 | 0.257 | 0.272 | 0.257 | 0.257 | 0.257 | 0.260 | 0.257 | 0.264 |
| A | 0.267 | 0.269 | 0.264 | 0.257 | 0.279 | 0.272 | 0.268 | 0.272 | 0.261 |
| B | 0.269 | 0.272 | 0.272 | 0.257 | 0.274 | 0.272 | 0.269 | 0.272 | 0.264 |
| C (exploratory) | 0.269 | 0.274 | 0.247 | 0.244 | 0.274 | 0.269 | 0.263 | 0.272 | 0.246 |

Every checkpoint: [tables/faq_by_checkpoint.csv](tables/faq_by_checkpoint.csv).

<!-- final-ledger -->

Final ledger snapshot of the A/B workflow: 16.551989 allocated GPU-hours; unknown-cost attempts: none. The total including the later additions is in Cost and limitations.
