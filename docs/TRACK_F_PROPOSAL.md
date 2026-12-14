# Experiment proposal

- Team / authors: Daniele (data, integration, GPU runs), Nipuni (CPT training), Edoardo (evaluation and analysis).
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): F, continued pretraining (CPT) of the supplied 50B English checkpoint.
- One-sentence research question: At the same budget of additional targets, how does 25% English replay change Italian adaptation and English retention compared with Italian-only CPT?
- Hypothesis and mechanism: Replaying English during CPT reduces English forgetting while still improving Italian, at the price of less Italian data within the same budget.
- Primary metric and exact success criterion: Full-vocabulary CE on a reserved 5M-target Italian test, evaluated once at the end on the original model and the final Run A and Run B, and on the frozen English L2 set (262,144 targets). Run A succeeds if CE_IT(A) < CE_IT(original). Replay is useful if Run B's English CE increase over the original is smaller than Run A's and CE_IT(B) < CE_IT(original). Comparisons are strict. All benchmarks are secondary and descriptive.
- Control and treatment (what changes, what is held fixed): Control is the original model. Run A trains on 100% Italian; Run B on 75% Italian and 25% English (the replay ablation). Both start from the same weights and share seed, optimizer, budget, schedule, tokenizer, architecture and evaluation.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM: 146,496,016 total and trainable (full training); 108,748,432 active per token; no auxiliary parameters. Measured peak VRAM 19.2 GiB.
- Starting seed or checkpoint SHA256 and inherited training budget: Seed 1337. Original checkpoint `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 49,999,872,000 inherited targets. Fresh optimizer and schedule for each run.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: Italian FineWeb2-HQ `ita_Latn` (revision `c0c06e9`) and English Ultra-FineWeb (revision `02c8564`), original tokenizer. Document-disjoint Italian splits of 1.5B train, 2M dev and 5M test targets, plus a 375M-target English replay pool. Run A sees 1.5B Italian targets; Run B sees 1.125B Italian and 375M English. Training data is deduplicated against held-out text; Italian training data is also screened against the benchmarks. No planned repetition.
- Training token budget, evaluation grid, learning-rate schedule: 1.5B targets per run, batch of 163,840 targets. Original optimizer (AdamW 6e-4, Muon 8e-4, weight decay 0.1), 5M-target warmup, constant phase, linear cooldown over the last 450M. Full-vocabulary loss, BF16. Italian dev and English CE every 50M targets; permanent checkpoints every 150M; benchmarks at all ten permanent checkpoints.
- GPU model/allocation, estimated per-run and total GPU-hours: One RTX 3090. About 7 GPU-hours per full run; 23.43 GPU-hours in total, see the ledger below.
- Pilot, correctness check, and ablation: A 20M-target pilot from the original weights, with a forced interruption and resume. CPU tests cover configuration, optimizer groups, ledger and reporting. Run B against Run A is the ablation.
- Stopping conditions and target-checkpoint saving: Each run stops at exactly 1.5B targets. Ten permanent checkpoints and the best Italian-dev checkpoint are kept; the comparison uses the final checkpoints. Invalid data or a non-finite loss stops the run.
- Final evaluation / untouched test plan: The Italian test is evaluated only after training, on the original model and the final Run A and Run B. Benchmarks: HellaSwag, PIQA, ARC-Easy and ARC-Challenge in English and Italian, and Evalita FAQ with its six prompts. Three fixed Italian prompts with greedy decoding (seed 1337, 96 tokens) give the demonstrations.
- Primary references and code revisions: `docs/TRACKS.md` (F), `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`; Evalita-LLM (Magnini et al. 2025, arXiv:2502.02289). Starter model, tokenizer, optimizer and generation code are reused. Benchmark versions are pinned in `experiments/evaluate/configs/evaluation_protocol.json`; each attempt saves its exact code revision.
- Known risks or uncertainties: One seed, so results are preliminary. FAQ may stay near chance at this model size. Run A and Run B compare equal total budgets, not equal Italian exposure. The Italian test was reserved by the group, so results are development-set results.

## Changes to the plan

- Before the pilot: learning rate, warmup, cooldown, full-vocabulary loss and the 20M pilot confirmed.
- Before the runs: the primary criterion above adopted; model compilation enabled for speed only; benchmarks fixed at all ten permanent checkpoints after the pilot.
- Exploratory additions: MultiBLiMP-ita evaluated post hoc on every checkpoint ([TRACK_F_POSTHOC_MULTIBLIMP.md](TRACK_F_POSTHOC_MULTIBLIMP.md)); Run C, LoRA on Run B's configuration ([TRACK_F_RUN_C_LORA.md](TRACK_F_RUN_C_LORA.md)).
- After the runs: Run C's raw evaluation records were found not to be retained ([TRACK_F_EVIDENCE_AVAILABILITY.md](TRACK_F_EVIDENCE_AVAILABILITY.md)).

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| Original | Original 50B model, no training | 1337 | 0 | 0.15 | IT test CE 4.160, EN CE 2.800 | Train Run A |
| Run A | 100% Italian CPT | 1337 | 1.5B | 7.17 | IT test CE 1.854, EN CE 4.320 | Train Run B with the same settings |
| Run B | 75% Italian / 25% English CPT | 1337 | 1.5B | 7.20 | IT test CE 1.888, EN CE 3.090; both criteria met | Exploratory LoRA run (Run C) |
| Run C | LoRA rank 64 on Run B's configuration | 1337 | 1.5B | 6.71 | IT test CE 2.244, EN CE 2.955 | LoRA learning-rate sweep, then seeds 1338 and 1339 |

Preparation, the pilot, demonstrations and reports bring the total to 23.43 GPU-hours, including one failed attempt. Every attempt is listed in [ledger.csv](../results/track_f/extra/run_c_lora/ledger.csv).
