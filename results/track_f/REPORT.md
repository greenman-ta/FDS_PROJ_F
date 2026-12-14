# Track F — Italian Continued Pretraining

## Question and claim

Compare the original MiniPLE checkpoint with continued pretraining Run A (100% Italian) and Run B (75% Italian / 25% English).

Primary and replay criteria are calculated below from saved final measurements; broader conclusions require interpretation.

## Primary criterion

Prespecified comparisons; seed 1337, preliminary point-estimate results. Equality does not meet a strict improvement criterion.

| Checkpoint | IT reserved-test CE | EN frozen CE | EN change from original |
|---|---:|---:|---:|
| baseline | 4.15995757824707 | 2.799484871327877 | 0.0 |
| run_a | 1.853591919532776 | 4.319630324840546 | 1.5201454535126686 |
| run_b | 1.888232594670105 | 3.0902697518467903 | 0.29078488051891327 |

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

The scientific peaks 0.0006/0.0008 are unchanged from the original. Full-vocabulary loss throughout CPT deliberately differs from the original sampled-softmax-to-full curriculum. Training loss is plotted separately from held-out CE.
Use actual non-padding targets; final budgets and mixture boundaries are exact, partial updates are counted, recovery replay adds exposures and cost. Dev IT (2M) / frozen EN (262,144) monitoring every 50M, recovery every 10M, permanents every 150M; best-dev is distinct from the final equal-budget comparison.
Final reserved IT test: 5M targets on original/final A/final B only. Benchmark evaluation is zero-shot, full coverage, batch 8, unchanged original prompts and pinned revisions. FAQ six-prompt means are secondary; context is 2048 and tokenizer vocabulary 32,768.
Parameter-free buffers of the default FP32 model: **10,485,760 bytes** across **25 instances**. All repeated RoPE cos/sin tables and local_mask are counted. These bytes exclude activations, KV cache and optimizer state; see tables/model_buffers.json.
Total/trainable/deployed parameters: 146,496,016; active unique forward scalars: 108,748,432 under the full-head/one-PLE-row convention; auxiliary: 0.

## Reproduction

From the repository root with the archived plan and evidence:

```bash
bash experiments/run_track_f.sh prepare --plan results/track_f/plan.json
bash experiments/run_track_f.sh pilot --plan results/track_f/plan.json
bash experiments/run_track_f.sh full --plan results/track_f/plan.json
bash experiments/run_track_f.sh report --plan results/track_f/plan.json
```

Resume by rerunning the same mode/plan command. Completed phases are skipped; existing training uses its recovery checkpoint. Full requires the completed pilot and approved common benchmark grid.

Equivalent full development evaluation for baseline (creates a fresh attempt):

```bash
python -m experiments.run_evaluation --experiment-id exp00_base50b --checkpoint /workspace/FDS_PROJ_F/baselines/50b/final_l3_mix.pt --data-dir baselines/validation --italian-data-dir /workspace/FDS_PROJ_F/runs/track_f/corpus/it/tokens --full --scientific --batch-size 8 --loss-batch-size 4 --loss-device cuda --loss-dtype bf16 --italian-target-count 2000000
```

Equivalent full development evaluation for run_a (creates a fresh attempt):

```bash
python -m experiments.run_evaluation --experiment-id exp01_a_it100_s1337 --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_a/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --italian-data-dir /workspace/FDS_PROJ_F/runs/track_f/corpus/it/tokens --full --scientific --batch-size 8 --loss-batch-size 4 --loss-device cuda --loss-dtype bf16 --italian-target-count 2000000
```

Equivalent full development evaluation for run_b (creates a fresh attempt):

```bash
python -m experiments.run_evaluation --experiment-id exp02_b_it75_en25_s1337 --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_b/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --italian-data-dir /workspace/FDS_PROJ_F/runs/track_f/corpus/it/tokens --full --scientific --batch-size 8 --loss-batch-size 4 --loss-device cuda --loss-dtype bf16 --italian-target-count 2000000
```

Fixed greedy demonstration commands (preserve all settings and prompts):

```bash
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/baselines/50b/final_l3_mix.pt --data-dir baselines/validation --prompt 'La mattina, prima di uscire di casa, Maria' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/baselines/50b/final_l3_mix.pt --data-dir baselines/validation --prompt 'L'"'"'acqua passa dallo stato liquido a quello gassoso quando' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/baselines/50b/final_l3_mix.pt --data-dir baselines/validation --prompt 'Il treno era in ritardo. Alla stazione, i passeggeri' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_a/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'La mattina, prima di uscire di casa, Maria' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_a/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'L'"'"'acqua passa dallo stato liquido a quello gassoso quando' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_a/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'Il treno era in ritardo. Alla stazione, i passeggeri' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_b/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'La mattina, prima di uscire di casa, Maria' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_b/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'L'"'"'acqua passa dallo stato liquido a quello gassoso quando' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
python scripts/generate.py --checkpoint /workspace/FDS_PROJ_F/runs/track_f/training/run_b/checkpoints/tokens_001500000000.pt --data-dir baselines/validation --prompt 'Il treno era in ritardo. Alla stazione, i passeggeri' --temperature 0 --top-k 0 --top-p 1 --seed 1337 --max-new-tokens 96 --no-compile --no-cuda-graph
```

Recorded code revisions: 99e2c6f5fc2e37847d8d04d65fea2436000d6d41, e1e1942d12ea8fe2ca8e1157dc2f6aac76e238d9
Exact executed subprocess commands, source snapshots/patch hashes, times and paths: ledger.csv. Model/data identities: checkpoints.md and tables/corpus_evidence.json. Package versions and device/driver/CPU/RAM/storage/thread evidence: tables/environment.json.

Correctness evidence (recorded outcomes, not inferred test scores):

```json
[
  {
    "check": "preflight CPU suites, starter and frozen references",
    "status": "completed",
    "attempt_id": "22202657f6fc4e258da77cb683a775a0",
    "log_path": "checks/preflight_22202657f6fc4e258da77cb683a775a0.log",
    "command": "[\"bash\", \"/workspace/FDS_PROJ_F/experiments/track_f/bootstrap.sh\", \"/workspace/FDS_PROJ_F/runs/track_f/attempts/environment_0e14716528b94b3eb2866e88d438b3da/spec.json\"]",
    "log_available": true
  },
  {
    "check": "pilot interruption/resume",
    "status": "passed",
    "source": "/workspace/FDS_PROJ_F/runs/track_f/pilot_resume_verified.json",
    "replayed_targets": 163840,
    "segments": 2
  }
]
```

## Results

### CE/PPL comparison

| Checkpoint | IT CE | EN CE | IT PPL | EN PPL | Delta IT CE | Delta EN CE |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4.1749 | 2.7995 | 65.0343 | 16.4362 | +0.0000 | +0.0000 |
| run_a | 1.8422 | 4.3196 | 6.3102 | 75.1608 | -2.3327 | +1.5201 |
| run_b | 1.8776 | 3.0903 | 6.5376 | 21.9830 | -2.2973 | +0.2908 |

Italian and English CE/PPL are reported separately. Do not interpret their absolute per-token values as directly comparable language performance.

## Benchmark results

### EN — scientific_full

| Experiment | Task | Metric | Accuracy | Std. error | N examples |
|---|---|---|---:|---:|---:|
| exp00_base50b @ 0 CPT targets | hellaswag | acc | 0.3293 | 0.0047 | N/A |
| exp00_base50b @ 0 CPT targets | hellaswag | acc_norm | 0.3923 | 0.0049 | N/A |
| exp00_base50b @ 0 CPT targets | piqa | acc | 0.6795 | 0.0109 | N/A |
| exp00_base50b @ 0 CPT targets | piqa | acc_norm | 0.6687 | 0.0110 | N/A |
| exp00_base50b @ 0 CPT targets | arc_easy | acc | 0.5838 | 0.0101 | N/A |
| exp00_base50b @ 0 CPT targets | arc_easy | acc_norm | 0.5210 | 0.0103 | N/A |
| exp00_base50b @ 0 CPT targets | arc_challenge | acc | 0.2602 | 0.0128 | N/A |
| exp00_base50b @ 0 CPT targets | arc_challenge | acc_norm | 0.2765 | 0.0131 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | hellaswag | acc | 0.2747 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | hellaswag | acc_norm | 0.2911 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | piqa | acc | 0.5642 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | piqa | acc_norm | 0.5680 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_easy | acc | 0.3590 | 0.0098 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_easy | acc_norm | 0.3481 | 0.0098 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_challenge | acc | 0.1920 | 0.0115 | N/A |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_challenge | acc_norm | 0.2287 | 0.0123 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | hellaswag | acc | 0.2700 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | hellaswag | acc_norm | 0.2851 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | piqa | acc | 0.5637 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | piqa | acc_norm | 0.5522 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_easy | acc | 0.3359 | 0.0097 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_easy | acc_norm | 0.3283 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_challenge | acc | 0.1937 | 0.0115 | N/A |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_challenge | acc_norm | 0.2406 | 0.0125 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | hellaswag | acc | 0.2720 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | hellaswag | acc_norm | 0.2825 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | piqa | acc | 0.5528 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | piqa | acc_norm | 0.5446 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_easy | acc | 0.3215 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_easy | acc_norm | 0.3178 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_challenge | acc | 0.1715 | 0.0110 | N/A |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_challenge | acc_norm | 0.2150 | 0.0120 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | hellaswag | acc | 0.2693 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | hellaswag | acc_norm | 0.2789 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | piqa | acc | 0.5609 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | piqa | acc_norm | 0.5506 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_easy | acc | 0.3060 | 0.0095 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_easy | acc_norm | 0.3194 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_challenge | acc | 0.1920 | 0.0115 | N/A |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_challenge | acc_norm | 0.2432 | 0.0125 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | hellaswag | acc | 0.2720 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | hellaswag | acc_norm | 0.2795 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | piqa | acc | 0.5577 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | piqa | acc_norm | 0.5533 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_easy | acc | 0.3245 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_easy | acc_norm | 0.3266 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_challenge | acc | 0.1937 | 0.0115 | N/A |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_challenge | acc_norm | 0.2227 | 0.0122 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | hellaswag | acc | 0.2692 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | hellaswag | acc_norm | 0.2778 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | piqa | acc | 0.5511 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | piqa | acc_norm | 0.5403 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_easy | acc | 0.3190 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_easy | acc_norm | 0.3157 | 0.0095 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_challenge | acc | 0.1920 | 0.0115 | N/A |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_challenge | acc_norm | 0.2201 | 0.0121 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | hellaswag | acc | 0.2665 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | hellaswag | acc_norm | 0.2774 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | piqa | acc | 0.5506 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | piqa | acc_norm | 0.5484 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_easy | acc | 0.3173 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_easy | acc_norm | 0.3123 | 0.0095 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_challenge | acc | 0.1834 | 0.0113 | N/A |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_challenge | acc_norm | 0.2227 | 0.0122 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | hellaswag | acc | 0.2745 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | hellaswag | acc_norm | 0.2813 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | piqa | acc | 0.5609 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | piqa | acc_norm | 0.5435 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_easy | acc | 0.3215 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_easy | acc_norm | 0.3262 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_challenge | acc | 0.1817 | 0.0113 | N/A |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_challenge | acc_norm | 0.2355 | 0.0124 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | hellaswag | acc | 0.2694 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | hellaswag | acc_norm | 0.2766 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | piqa | acc | 0.5588 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | piqa | acc_norm | 0.5501 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_easy | acc | 0.3093 | 0.0095 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_easy | acc_norm | 0.3169 | 0.0095 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_challenge | acc | 0.1715 | 0.0110 | N/A |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_challenge | acc_norm | 0.2235 | 0.0122 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | hellaswag | acc | 0.2708 | 0.0044 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | hellaswag | acc_norm | 0.2774 | 0.0045 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | piqa | acc | 0.5615 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | piqa | acc_norm | 0.5473 | 0.0116 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_easy | acc | 0.3190 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_easy | acc_norm | 0.3287 | 0.0096 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_challenge | acc | 0.1749 | 0.0111 | N/A |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_challenge | acc_norm | 0.2270 | 0.0122 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | hellaswag | acc | 0.2988 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | hellaswag | acc_norm | 0.3250 | 0.0047 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | piqa | acc | 0.6164 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | piqa | acc_norm | 0.6181 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_easy | acc | 0.4840 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_easy | acc_norm | 0.4625 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_challenge | acc | 0.2108 | 0.0119 | N/A |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_challenge | acc_norm | 0.2432 | 0.0125 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | hellaswag | acc | 0.2911 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | hellaswag | acc_norm | 0.3219 | 0.0047 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | piqa | acc | 0.6202 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | piqa | acc_norm | 0.6148 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_easy | acc | 0.4777 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_easy | acc_norm | 0.4390 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_challenge | acc | 0.1945 | 0.0116 | N/A |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_challenge | acc_norm | 0.2474 | 0.0126 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | hellaswag | acc | 0.2959 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | hellaswag | acc_norm | 0.3166 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | piqa | acc | 0.6251 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | piqa | acc_norm | 0.6137 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_easy | acc | 0.4747 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_easy | acc_norm | 0.4251 | 0.0101 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_challenge | acc | 0.2090 | 0.0119 | N/A |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_challenge | acc_norm | 0.2457 | 0.0126 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | hellaswag | acc | 0.2951 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | hellaswag | acc_norm | 0.3155 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | piqa | acc | 0.6175 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | piqa | acc_norm | 0.6153 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_easy | acc | 0.4777 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_easy | acc_norm | 0.4293 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_challenge | acc | 0.2125 | 0.0120 | N/A |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_challenge | acc_norm | 0.2483 | 0.0126 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | hellaswag | acc | 0.2937 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | hellaswag | acc_norm | 0.3160 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | piqa | acc | 0.6240 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | piqa | acc_norm | 0.6143 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_easy | acc | 0.4844 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_easy | acc_norm | 0.4327 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_challenge | acc | 0.2005 | 0.0117 | N/A |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_challenge | acc_norm | 0.2602 | 0.0128 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | hellaswag | acc | 0.2932 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | hellaswag | acc_norm | 0.3118 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | piqa | acc | 0.6197 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | piqa | acc_norm | 0.6028 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_easy | acc | 0.4811 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_easy | acc_norm | 0.4306 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_challenge | acc | 0.1971 | 0.0116 | N/A |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_challenge | acc_norm | 0.2466 | 0.0126 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | hellaswag | acc | 0.2918 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | hellaswag | acc_norm | 0.3177 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | piqa | acc | 0.6110 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | piqa | acc_norm | 0.6083 | 0.0114 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_easy | acc | 0.4971 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_easy | acc_norm | 0.4524 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_challenge | acc | 0.2125 | 0.0120 | N/A |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_challenge | acc_norm | 0.2474 | 0.0126 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | hellaswag | acc | 0.2934 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | hellaswag | acc_norm | 0.3191 | 0.0047 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | piqa | acc | 0.6251 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | piqa | acc_norm | 0.6235 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_easy | acc | 0.4966 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_easy | acc_norm | 0.4474 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_challenge | acc | 0.2167 | 0.0120 | N/A |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_challenge | acc_norm | 0.2568 | 0.0128 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | hellaswag | acc | 0.2945 | 0.0045 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | hellaswag | acc_norm | 0.3219 | 0.0047 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | piqa | acc | 0.6453 | 0.0112 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | piqa | acc_norm | 0.6311 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_easy | acc | 0.5122 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_easy | acc_norm | 0.4516 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_challenge | acc | 0.2159 | 0.0120 | N/A |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_challenge | acc_norm | 0.2551 | 0.0127 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | hellaswag | acc | 0.2990 | 0.0046 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | hellaswag | acc_norm | 0.3297 | 0.0047 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | piqa | acc | 0.6398 | 0.0112 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | piqa | acc_norm | 0.6279 | 0.0113 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_easy | acc | 0.5088 | 0.0103 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_easy | acc_norm | 0.4545 | 0.0102 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_challenge | acc | 0.2201 | 0.0121 | N/A |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_challenge | acc_norm | 0.2568 | 0.0128 | N/A |

### IT — scientific_full

| Experiment | Task | Metric | Accuracy | Std. error | N examples |
|---|---|---|---:|---:|---:|
| exp00_base50b @ 0 CPT targets | hellaswag_ita | acc | 0.2699 | 0.0044 | 10042 |
| exp00_base50b @ 0 CPT targets | hellaswag_ita | acc_norm | 0.2932 | 0.0045 | 10042 |
| exp00_base50b @ 0 CPT targets | arc_easy_ita | acc | 0.2723 | 0.0091 | 2376 |
| exp00_base50b @ 0 CPT targets | arc_easy_ita | acc_norm | 0.3005 | 0.0094 | 2376 |
| exp00_base50b @ 0 CPT targets | arc_challenge_ita | acc | 0.1741 | 0.0111 | 1172 |
| exp00_base50b @ 0 CPT targets | arc_challenge_ita | acc_norm | 0.2500 | 0.0127 | 1172 |
| exp00_base50b @ 0 CPT targets | itabench_piqa_it-it | acc | 0.5108 | 0.0121 | 1713 |
| exp00_base50b @ 0 CPT targets | itabench_piqa_it-it | acc_norm | 0.5301 | 0.0121 | 1713 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2594 | 0.0219 | 401 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2569 | 0.0218 | 401 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2718 | 0.0222 | 401 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2569 | 0.0218 | 401 |
| exp00_base50b @ 0 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | hellaswag_ita | acc | 0.2804 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | hellaswag_ita | acc_norm | 0.3036 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_easy_ita | acc | 0.3266 | 0.0096 | 2376 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_easy_ita | acc_norm | 0.3249 | 0.0096 | 2376 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_challenge_ita | acc | 0.1741 | 0.0111 | 1172 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | arc_challenge_ita | acc_norm | 0.2491 | 0.0126 | 1172 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | itabench_piqa_it-it | acc | 0.5698 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5826 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2618 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2594 | 0.0219 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2544 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2544 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | hellaswag_ita | acc | 0.2842 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | hellaswag_ita | acc_norm | 0.3015 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_easy_ita | acc | 0.3405 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_easy_ita | acc_norm | 0.3359 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_challenge_ita | acc | 0.1877 | 0.0114 | 1172 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | arc_challenge_ita | acc_norm | 0.2543 | 0.0127 | 1172 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | itabench_piqa_it-it | acc | 0.5674 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5879 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2618 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2344 | 0.0212 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2294 | 0.0210 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2693 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | hellaswag_ita | acc | 0.2870 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | hellaswag_ita | acc_norm | 0.3084 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_easy_ita | acc | 0.3405 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_easy_ita | acc_norm | 0.3262 | 0.0096 | 2376 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_challenge_ita | acc | 0.2150 | 0.0120 | 1172 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | arc_challenge_ita | acc_norm | 0.2526 | 0.0127 | 1172 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | itabench_piqa_it-it | acc | 0.5686 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5768 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2643 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2618 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2643 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2643 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | hellaswag_ita | acc | 0.2854 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | hellaswag_ita | acc_norm | 0.3058 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_easy_ita | acc | 0.3586 | 0.0098 | 2376 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_easy_ita | acc_norm | 0.3409 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_challenge_ita | acc | 0.1997 | 0.0117 | 1172 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | arc_challenge_ita | acc_norm | 0.2517 | 0.0127 | 1172 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | itabench_piqa_it-it | acc | 0.5779 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5925 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2618 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2643 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2544 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | hellaswag_ita | acc | 0.2875 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | hellaswag_ita | acc_norm | 0.3085 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_easy_ita | acc | 0.3632 | 0.0099 | 2376 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_easy_ita | acc_norm | 0.3396 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_challenge_ita | acc | 0.1937 | 0.0115 | 1172 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | arc_challenge_ita | acc_norm | 0.2474 | 0.0126 | 1172 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | itabench_piqa_it-it | acc | 0.5727 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5879 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2693 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2544 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2768 | 0.0224 | 401 |
| exp01_a_it100_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | hellaswag_ita | acc | 0.2876 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | hellaswag_ita | acc_norm | 0.3137 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_easy_ita | acc | 0.3670 | 0.0099 | 2376 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_easy_ita | acc_norm | 0.3451 | 0.0098 | 2376 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_challenge_ita | acc | 0.1741 | 0.0111 | 1172 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | arc_challenge_ita | acc_norm | 0.2398 | 0.0125 | 1172 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | itabench_piqa_it-it | acc | 0.5803 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5925 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2469 | 0.0216 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2519 | 0.0217 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2768 | 0.0224 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | hellaswag_ita | acc | 0.2874 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | hellaswag_ita | acc_norm | 0.3154 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_easy_ita | acc | 0.3464 | 0.0098 | 2376 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_easy_ita | acc_norm | 0.3346 | 0.0097 | 2376 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_challenge_ita | acc | 0.1928 | 0.0115 | 1172 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | arc_challenge_ita | acc_norm | 0.2415 | 0.0125 | 1172 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | itabench_piqa_it-it | acc | 0.5604 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5972 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2793 | 0.0224 | 401 |
| exp01_a_it100_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | hellaswag_ita | acc | 0.2920 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | hellaswag_ita | acc_norm | 0.3193 | 0.0047 | 10042 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_easy_ita | acc | 0.3834 | 0.0100 | 2376 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_easy_ita | acc_norm | 0.3506 | 0.0098 | 2376 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_challenge_ita | acc | 0.1749 | 0.0111 | 1172 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | arc_challenge_ita | acc_norm | 0.2483 | 0.0126 | 1172 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | itabench_piqa_it-it | acc | 0.5733 | 0.0120 | 1713 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5902 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2693 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | hellaswag_ita | acc | 0.2929 | 0.0045 | 10042 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | hellaswag_ita | acc_norm | 0.3246 | 0.0047 | 10042 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_easy_ita | acc | 0.3796 | 0.0100 | 2376 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_easy_ita | acc_norm | 0.3603 | 0.0099 | 2376 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_challenge_ita | acc | 0.1724 | 0.0110 | 1172 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | arc_challenge_ita | acc_norm | 0.2466 | 0.0126 | 1172 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | itabench_piqa_it-it | acc | 0.5768 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5989 | 0.0118 | 1713 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2693 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2718 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp01_a_it100_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2768 | 0.0224 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | hellaswag_ita | acc | 0.2976 | 0.0046 | 10042 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | hellaswag_ita | acc_norm | 0.3282 | 0.0047 | 10042 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_easy_ita | acc | 0.3868 | 0.0100 | 2376 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_easy_ita | acc_norm | 0.3531 | 0.0098 | 2376 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_challenge_ita | acc | 0.1971 | 0.0116 | 1172 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | arc_challenge_ita | acc_norm | 0.2568 | 0.0128 | 1172 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | itabench_piqa_it-it | acc | 0.5791 | 0.0119 | 1713 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.6001 | 0.0118 | 1713 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2693 | 0.0222 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2643 | 0.0220 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2793 | 0.0224 | 401 |
| exp01_a_it100_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | hellaswag_ita | acc | 0.2808 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | hellaswag_ita | acc_norm | 0.3017 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_easy_ita | acc | 0.3321 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_easy_ita | acc_norm | 0.3342 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_challenge_ita | acc | 0.1715 | 0.0110 | 1172 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | arc_challenge_ita | acc_norm | 0.2500 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | itabench_piqa_it-it | acc | 0.5569 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5552 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2618 | 0.0220 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2594 | 0.0219 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2768 | 0.0224 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 150000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2643 | 0.0220 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | hellaswag_ita | acc | 0.2813 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | hellaswag_ita | acc_norm | 0.3076 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_easy_ita | acc | 0.3468 | 0.0098 | 2376 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_easy_ita | acc_norm | 0.3316 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_challenge_ita | acc | 0.1715 | 0.0110 | 1172 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | arc_challenge_ita | acc_norm | 0.2415 | 0.0125 | 1172 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | itabench_piqa_it-it | acc | 0.5546 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5657 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2544 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 300000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2768 | 0.0224 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | hellaswag_ita | acc | 0.2859 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | hellaswag_ita | acc_norm | 0.3046 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_easy_ita | acc | 0.3422 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_easy_ita | acc_norm | 0.3401 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_challenge_ita | acc | 0.1869 | 0.0114 | 1172 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | arc_challenge_ita | acc_norm | 0.2509 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | itabench_piqa_it-it | acc | 0.5593 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5879 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 450000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | hellaswag_ita | acc | 0.2852 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | hellaswag_ita | acc_norm | 0.3115 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_easy_ita | acc | 0.3573 | 0.0098 | 2376 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_easy_ita | acc_norm | 0.3316 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_challenge_ita | acc | 0.1971 | 0.0116 | 1172 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | arc_challenge_ita | acc_norm | 0.2611 | 0.0128 | 1172 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | itabench_piqa_it-it | acc | 0.5674 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5844 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2494 | 0.0216 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2594 | 0.0219 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 600000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2643 | 0.0220 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | hellaswag_ita | acc | 0.2870 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | hellaswag_ita | acc_norm | 0.3134 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_easy_ita | acc | 0.3552 | 0.0098 | 2376 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_easy_ita | acc_norm | 0.3422 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_challenge_ita | acc | 0.1869 | 0.0114 | 1172 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | arc_challenge_ita | acc_norm | 0.2491 | 0.0126 | 1172 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | itabench_piqa_it-it | acc | 0.5657 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5855 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2519 | 0.0217 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 750000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2768 | 0.0224 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | hellaswag_ita | acc | 0.2899 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | hellaswag_ita | acc_norm | 0.3140 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_easy_ita | acc | 0.3628 | 0.0099 | 2376 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_easy_ita | acc_norm | 0.3434 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_challenge_ita | acc | 0.1945 | 0.0116 | 1172 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | arc_challenge_ita | acc_norm | 0.2534 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | itabench_piqa_it-it | acc | 0.5593 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5890 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2618 | 0.0220 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2369 | 0.0213 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 900000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | hellaswag_ita | acc | 0.2895 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | hellaswag_ita | acc_norm | 0.3121 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_easy_ita | acc | 0.3712 | 0.0099 | 2376 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_easy_ita | acc_norm | 0.3434 | 0.0097 | 2376 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_challenge_ita | acc | 0.1997 | 0.0117 | 1172 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | arc_challenge_ita | acc_norm | 0.2551 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | itabench_piqa_it-it | acc | 0.5709 | 0.0120 | 1713 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5937 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2643 | 0.0220 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1050000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | hellaswag_ita | acc | 0.2892 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | hellaswag_ita | acc_norm | 0.3181 | 0.0046 | 10042 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_easy_ita | acc | 0.3687 | 0.0099 | 2376 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_easy_ita | acc_norm | 0.3531 | 0.0098 | 2376 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_challenge_ita | acc | 0.1962 | 0.0116 | 1172 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | arc_challenge_ita | acc_norm | 0.2551 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | itabench_piqa_it-it | acc | 0.5773 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.5972 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2668 | 0.0221 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 1200000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | hellaswag_ita | acc | 0.2910 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | hellaswag_ita | acc_norm | 0.3209 | 0.0047 | 10042 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_easy_ita | acc | 0.3809 | 0.0100 | 2376 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_easy_ita | acc_norm | 0.3548 | 0.0098 | 2376 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_challenge_ita | acc | 0.1945 | 0.0116 | 1172 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | arc_challenge_ita | acc_norm | 0.2585 | 0.0128 | 1172 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | itabench_piqa_it-it | acc | 0.5797 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.6071 | 0.0118 | 1713 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2768 | 0.0224 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2594 | 0.0219 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2768 | 0.0224 | 401 |
| exp02_b_it75_en25_s1337 @ 1350000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | hellaswag_ita | acc | 0.2938 | 0.0045 | 10042 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | hellaswag_ita | acc_norm | 0.3256 | 0.0047 | 10042 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_easy_ita | acc | 0.3855 | 0.0100 | 2376 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_easy_ita | acc_norm | 0.3603 | 0.0099 | 2376 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_challenge_ita | acc | 0.1911 | 0.0115 | 1172 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | arc_challenge_ita | acc_norm | 0.2517 | 0.0127 | 1172 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | itabench_piqa_it-it | acc | 0.5832 | 0.0119 | 1713 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | itabench_piqa_it-it | acc_norm | 0.6007 | 0.0118 | 1713 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-1 | acc | 0.2693 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-2 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-3 | acc | 0.2718 | 0.0222 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-4 | acc | 0.2569 | 0.0218 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-5 | acc | 0.2743 | 0.0223 | 401 |
| exp02_b_it75_en25_s1337 @ 1500000000 CPT targets | evalita-mp_faq_prompt-6 | acc | 0.2718 | 0.0222 | 401 |


## Evaluation execution status

| Experiment | Run | Status | Kind | EN coverage | IT coverage | EN targets | IT targets | Reason |
|---|---|---|---|---|---|---:|---:|---|
| exp00_base50b | evaluation_eval_baseline_59046646c78e4d3baebd4237e48328b9 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| pilot_it100_s1337 | evaluation_eval_pilot_564f21ac2e9845488b1dcb3339812b45 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_1050000000_009dcaa953b6431b85279a870387fecf | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_1200000000_17e330ef4f1e4fbd82ebcd8cda2dcb38 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_1350000000_0f578b3a13194719a956af107a99468d | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_1500000000_2125cff2cca540ffb1ee60331b69f668 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_150000000_312ef71c5ab14019803a2cd08331c26c | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_300000000_a3d1b5af6ade4f01b9fef6793827541b | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_450000000_f1f6ec26caa64015bbd8de923ade3497 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_600000000_1d132f536be24aca9127317cde0f275c | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_750000000_fcbf2342fae64ffc8480e2496a049304 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp01_a_it100_s1337 | evaluation_eval_run_a_900000000_6e36a031dd3d4f6ba45c0765fe739ffd | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_1050000000_63c3b32cd13c4f1f886750114f2fb361 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_1200000000_cf59c63e448140f7868b512e5eda0fd2 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_1350000000_b694dbce8f914f02b853533bf090d888 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_1500000000_8e63a4ff952045eebab5ed0d4c148154 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_150000000_e83d823af0d8425e8f78269ce372ed05 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_300000000_253c818faca8423bb6a56d20750c53ea | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_450000000_799304b418714390a9645069a5ca2fba | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_600000000_428afb30542b4aceadd3aabf1c724e82 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_750000000_a5265b527cf64f669923f0feb2e6b288 | completed | scientific_full | full | full | 262144 | 2000000 | — |
| exp02_b_it75_en25_s1337 | evaluation_eval_run_b_900000000_c09da4ca7758433c8204911ad4f07d5b | completed | scientific_full | full | full | 262144 | 2000000 | — |
|  | evaluation_test_baseline_89c64fec7f544021a18257287e61bcfb | completed | italian_test_only | unknown | full | N/A | 5000000 | — |
|  | evaluation_test_run_a_23eb8be77f454665ba7ebe02469bd5b2 | completed | italian_test_only | unknown | full | N/A | 5000000 | — |
|  | evaluation_test_run_b_3fac313a11ca46fba4ceefa5e4f010cb | completed | italian_test_only | unknown | full | N/A | 5000000 | — |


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

### Document length distribution

| Statistic | IT dev | EN reference |
|---|---:|---:|
| mean | 1074.9393 | 860.0775 |
| median | 495.0000 | 451 |
| p90 | 2344.2000 | 1605.6000 |
| p99 | 9747.3700 | 7785.6000 |
| max | 35840 | 43120 |

### Word segmentation

| Metric | IT dev | EN reference |
|---|---:|---:|
| Words | 851155 | 3722875 |
| One token | 0.3270 | 0.5646 |
| Two tokens | 0.2302 | 0.2652 |
| Three or more tokens | 0.4428 | 0.1702 |


Word fertility uses whitespace-delimited words tokenized individually without special tokens.
The byte-fallback share is not applicable to the original ByteLevel BPE tokenizer because explicit byte fallback is disabled.


## Data and tokenizer provenance

| Property | IT dev | EN reference |
|---|---|---|
| Raw document source | /workspace/FDS_PROJ_F/runs/track_f/corpus/it/raw/dev.jsonl.gz | /workspace/FDS_PROJ_F/runs/track_f/corpus/en/reference/reference.jsonl.gz |
| Raw SHA-256 | 5fa740affff3301700462db80ae2b3870e262cdc7d2d9216ea7f9047dba0d431 | c4698b8f41ef5e936a003a1853efb50510984689671f3401cae94c01315e42fa |
| Tokenizer | /workspace/FDS_PROJ_F/baselines/validation/tokenizer.json | /workspace/FDS_PROJ_F/baselines/validation/tokenizer.json |
| Tokenizer SHA-256 | 78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272 | 78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272 |

### Sampling policy

- it_dev: all documents in the saved raw split; no subsampling.
- en_reference: all documents in the saved raw split; no subsampling.


### Training and resource measurements

| Configuration | Total / trainable params | Consumed tokens | Fixed CE (EN) | Target reached? | Time to target | GPU-hours | Peak VRAM allocated / reserved GiB | IT test CE | IT dev CE | FAQ mean (six) |
|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|
| Control (original) | 146496016 / 146496016 | 0 | 2.7994849 | n/a: reference | n/a: Track F | 0.13814043 | not recorded / not recorded | 4.1599576 | 4.1749144 | 0.25976725 |
| Candidate (A) | 146496016 / 146496016 | 1500000000 | 4.3196303 | yes | n/a: Track F | 7.0929895 | 19.247762 / 19.505859 | 1.8535919 | 1.8421693 | 0.2680798 |
| Ablation (B) | 146496016 / 146496016 | 1500000000 | 3.0902698 | yes | n/a: Track F | 7.1191626 | 19.247762 / 19.505859 | 1.8882326 | 1.8775733 | 0.26932668 |

Consumed tokens include additional CPT targets plus replay exposures; logical checkpoint positions and replay are also saved separately. Inherited pretraining is 49,999,872,000 targets.
GPU-hours include configuration resolution and every training and evaluation attempt attributable to that row, including failures and final test. Preparation, pilot, shared demo and packaging remain in the all-attempt ledger total, not arbitrarily split between rows.
Peak VRAM is the observed training peak, including setup; evaluation allocator peaks and the original model peak are not recorded. Missing costs remain unknown. A uses the Italian criterion; B uses the joint replay criterion.

## Interpretation

To be completed after reviewing the actual results, including Italian adaptation and English retention.

## Cost and limitations

EN frozen L2 is the public development set. The Italian test is a document-disjoint split reserved by the team and evaluated only in the final stage, once per original/final A/final B checkpoint, without tuning on its results. No instructor-held-out test set was supplied; conclusions are labelled development-set results.

Known all-attempt allocated GPU-hours: 16.541931; unknown-cost attempts: ['e319f1530b36492c91a395b59f255467'].
Process-level wall time below includes attributable training/evaluation attempts; loop-boundary gaps are separate diagnostics and are not added as GPU compute.

| Run | Process wall seconds | Gap seconds | Unknown gaps |
|---|---:|---:|---:|
| Control (original) | 497.3055376059492 | 0 | 0 |
| Candidate (A) | 25534.762376362807 | 0 | 0 |
| Ablation (B) | 25628.985245507094 | 0 | 0 |

A gap includes downtime and any setup before the next training-loop start. An abrupt kill without a segment_end leaves the gap unknown. See resource_results.json and raw segment records.
Single seed: preliminary. Interpret effect sizes and representative failures, retain failed attempts, and propose the next experiment. Benchmark scores are secondary.

## Artifact index and references

- CE/PPL CSV: /workspace/FDS_PROJ_F/results/track_f/loss_comparison.csv
- Benchmark CSV: /workspace/FDS_PROJ_F/results/track_f/tables/benchmark_metrics.csv
- Tokenizer statistics: /workspace/FDS_PROJ_F/runs/track_f/attempts/tokenizer_ed4f3207112b4c5997bc88633f63535e/tokenizer/tokenizer_stats.json
- Evaluation protocol: experiments/evaluate/configs/evaluation_protocol.json

Checkpoint hashes/loading: checkpoints.md; raw logs/configurations: ledger.csv and the work directory; data provenance: tables/corpus_evidence.json.


## Recorded experiment evidence

Single seed 1337: preliminary descriptive results.
For declared methods, reproduction commands and interpretation requirements see [proposal](PROPOSAL.md) and docs/TRACK_F_RUNBOOK.md.
Both CPT runs independently start from the original 50B checkpoint; inherited targets: 49,999,872,000.
Total = trainable = deployed parameters: 146,496,016; auxiliary parameters: 0.
Active unique scalars per full-vocabulary forward token: 108,748,432, counting the dense tied head in full and one PLE row (total − 37,748,736 + 1,152). All PLE rows still count toward total size and VRAM.

### Cost accounting

Recorded allocated-GPU hours across ledger attempts: 16.541931.
Attempts with unknown duration: ['e319f1530b36492c91a395b59f255467'].
Allocation time includes CPU preparation while the GPU is reserved; it is not GPU kernel time. Training-loop segment durations below are diagnostics, already contained in process-level ledger costs.

| Run | CPT targets | Replayed targets | Replayed updates | Loop seconds | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| run_a | 1500000000 | 0 | 0 | 21249.189 | 19.247762203216553 | 19.505859375 |
| run_b | 1500000000 | 0 | 0 | 21415.447 | 19.247762203216553 | 19.505859375 |

Environment and segment details: [training evidence](tables/training_evidence.json).
Open segments carry incomplete timing; see the ledger and raw logs.

### Corpus and filtering

#### IT

```json
{
  "source": {
    "id": "epfml/FineWeb2-HQ",
    "config": "ita_Latn",
    "revision": "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
    "source_split": "train",
    "text_field": "text"
  },
  "requested_targets": {
    "dev": 2000000,
    "test": 5000000,
    "train": 1500000000
  },
  "screening": {
    "status": "passed",
    "near_duplicate": {
      "method": "minhash_lsh_word5",
      "num_perm": 128,
      "bands": 16,
      "rows": 8,
      "threshold": 0.8,
      "seed": 1337,
      "heldout_documents_indexed": 6412
    },
    "train_documents_checked": 1302185,
    "train_documents_excluded": 18,
    "benchmark": {
      "enabled": true,
      "method": "word_13gram_blake2b64",
      "ngram_words": 13,
      "texts_by_task": {
        "hellaswag_ita": 50210,
        "arc_easy_ita": 11877,
        "arc_challenge_ita": 5859,
        "itabench_piqa_it-it": 5139,
        "evalita-mp_faq_prompt-1": 2005,
        "evalita-mp_faq_prompt-2": 2005,
        "evalita-mp_faq_prompt-3": 2005,
        "evalita-mp_faq_prompt-4": 2005,
        "evalita-mp_faq_prompt-5": 2005,
        "evalita-mp_faq_prompt-6": 2005
      }
    }
  },
  "exact_overlap": {
    "method": "exact_utf8_sha256",
    "status": "passed",
    "scan_complete": true,
    "documents_checked": {
      "dev": 1862,
      "test": 4550,
      "train": 1302167
    },
    "within_split_repeats": {
      "dev": 0,
      "test": 0,
      "train": 5
    },
    "first_overlap": null
  }
}
```

#### EN

```json
{
  "source": {
    "id": "openbmb/Ultra-FineWeb",
    "revision": "02c85641e3d19a854be2e09139c25adaa9518063",
    "source_split": "en",
    "text_field": "content",
    "component": "L2"
  },
  "requested_targets": {
    "train": 375000000
  },
  "screening": {
    "status": "passed",
    "near_duplicate": {
      "method": "minhash_lsh_word5",
      "num_perm": 128,
      "bands": 16,
      "rows": 8,
      "threshold": 0.8,
      "seed": 1337,
      "heldout_documents_indexed": 5809
    },
    "train_documents_checked": 446201,
    "train_documents_excluded": 694,
    "benchmark": {
      "enabled": false,
      "method": "word_13gram_blake2b64",
      "ngram_words": 13,
      "texts_by_task": {}
    }
  },
  "exact_overlap": {
    "method": "exact_utf8_sha256",
    "status": "passed",
    "scan_complete": true,
    "documents_checked": {
      "reference": 5809,
      "train": 445507
    },
    "within_split_repeats": {
      "reference": 5,
      "train": 2624
    },
    "first_overlap": null
  }
}
```

Run A: 1,500,000,000 IT targets. Run B: 1,125,000,000 IT + 375,000,000 EN targets.

### Reserved Italian test (separate from dev)

| Checkpoint | CE | Perplexity | Evaluated targets |
|---|---:|---:|---:|
| baseline | 4.159958 | 64.068805 | 5000000 |
| run_a | 1.853592 | 6.382705 | 5000000 |
| run_b | 1.888233 | 6.607680 | 5000000 |

### Monitoring coverage and configured schedule

- run_a (exp01_a_it100_s1337): complete_observations; observations through 1,500,000,000 / 1,500,000,000 CPT targets; logged training reached 1,500,000,000. Missing due monitors: none. Warmup ends at 5,000,000; cooldown starts at 1,050,000,000. Configured peaks: AdamW 0.0006, Muon 0.0008.
- run_b (exp02_b_it75_en25_s1337): complete_observations; observations through 1,500,000,000 / 1,500,000,000 CPT targets; logged training reached 1,500,000,000. Missing due monitors: none. Warmup ends at 5,000,000; cooldown starts at 1,050,000,000. Configured peaks: AdamW 0.0006, Muon 0.0008.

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

Failure case and interpretation: **requires human review of these saved outputs**. Select a meaningful failure, explain it, and propose the next experiment; numerical criteria below remain preliminary.

### Evalita-LLM FAQ by checkpoint and answer format

Prompts 1, 2, 5, 6 score complete text answers (cloze/text-answer group); prompts 3, 4 score answer letters. All original prompts are unchanged. The overall mean weights each of the six prompts equally, not each group equally. These are correlated prompt variants on the same examples, not independent samples.

| Experiment / hash | P1 | P2 | P3 | P4 | P5 | P6 | All six | Text answers | Letters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp00_base50b [957249a427b3] | 0.259352 | 0.256858 | 0.271820 | 0.256858 | 0.256858 | 0.256858 | 0.259767 | 0.257481 | 0.264339 |
| exp01_a_it100_s1337 [7f553fed049c] | 0.261845 | 0.259352 | 0.274314 | 0.266833 | 0.254364 | 0.254364 | 0.261845 | 0.257481 | 0.270574 |
| exp01_a_it100_s1337 [39cfd3926734] | 0.261845 | 0.256858 | 0.234414 | 0.229426 | 0.266833 | 0.269327 | 0.253117 | 0.263716 | 0.231920 |
| exp01_a_it100_s1337 [79bed6e4908b] | 0.264339 | 0.261845 | 0.264339 | 0.256858 | 0.264339 | 0.266833 | 0.263092 | 0.264339 | 0.260599 |
| exp01_a_it100_s1337 [eb304933b408] | 0.266833 | 0.261845 | 0.264339 | 0.254364 | 0.266833 | 0.266833 | 0.263508 | 0.265586 | 0.259352 |
| exp01_a_it100_s1337 [5b298b139c1e] | 0.266833 | 0.269327 | 0.256858 | 0.254364 | 0.276808 | 0.271820 | 0.266002 | 0.271197 | 0.255611 |
| exp01_a_it100_s1337 [18e0aa0cc93f] | 0.271820 | 0.271820 | 0.246883 | 0.251870 | 0.274314 | 0.276808 | 0.265586 | 0.273691 | 0.249377 |
| exp01_a_it100_s1337 [d33a3069f696] | 0.271820 | 0.274314 | 0.259352 | 0.256858 | 0.279302 | 0.274314 | 0.269327 | 0.274938 | 0.258105 |
| exp01_a_it100_s1337 [fb44f9186dd8] | 0.271820 | 0.269327 | 0.259352 | 0.256858 | 0.274314 | 0.271820 | 0.267249 | 0.271820 | 0.258105 |
| exp01_a_it100_s1337 [cb11d2378506] | 0.269327 | 0.271820 | 0.259352 | 0.256858 | 0.274314 | 0.276808 | 0.268080 | 0.273067 | 0.258105 |
| exp01_a_it100_s1337 [547a19b349ca] | 0.266833 | 0.269327 | 0.264339 | 0.256858 | 0.279302 | 0.271820 | 0.268080 | 0.271820 | 0.260599 |
| exp02_b_it75_en25_s1337 [67ed8d394f76] | 0.261845 | 0.259352 | 0.276808 | 0.274314 | 0.271820 | 0.264339 | 0.268080 | 0.264339 | 0.275561 |
| exp02_b_it75_en25_s1337 [a60aed9808b6] | 0.269327 | 0.266833 | 0.259352 | 0.254364 | 0.274314 | 0.276808 | 0.266833 | 0.271820 | 0.256858 |
| exp02_b_it75_en25_s1337 [2790946a3c08] | 0.274314 | 0.269327 | 0.256858 | 0.256858 | 0.274314 | 0.274314 | 0.267664 | 0.273067 | 0.256858 |
| exp02_b_it75_en25_s1337 [7d033c05986d] | 0.269327 | 0.266833 | 0.249377 | 0.259352 | 0.271820 | 0.264339 | 0.263508 | 0.268080 | 0.254364 |
| exp02_b_it75_en25_s1337 [38c2d357118a] | 0.266833 | 0.274314 | 0.269327 | 0.251870 | 0.266833 | 0.276808 | 0.267664 | 0.271197 | 0.260599 |
| exp02_b_it75_en25_s1337 [42498e5a8c63] | 0.266833 | 0.271820 | 0.261845 | 0.236908 | 0.269327 | 0.269327 | 0.262677 | 0.269327 | 0.249377 |
| exp02_b_it75_en25_s1337 [c1312a2ddf0b] | 0.269327 | 0.264339 | 0.259352 | 0.256858 | 0.269327 | 0.269327 | 0.264755 | 0.268080 | 0.258105 |
| exp02_b_it75_en25_s1337 [828260d49be8] | 0.266833 | 0.271820 | 0.256858 | 0.256858 | 0.274314 | 0.274314 | 0.266833 | 0.271820 | 0.256858 |
| exp02_b_it75_en25_s1337 [38c65e42ad61] | 0.276808 | 0.269327 | 0.259352 | 0.256858 | 0.276808 | 0.274314 | 0.268911 | 0.274314 | 0.258105 |
| exp02_b_it75_en25_s1337 [c6d80c91e629] | 0.269327 | 0.271820 | 0.271820 | 0.256858 | 0.274314 | 0.271820 | 0.269327 | 0.271820 | 0.264339 |

<!-- final-ledger -->

Final ledger snapshot: 16.551989 known allocated GPU-hours; unknown-cost attempts: none. The final ledger supersedes earlier snapshot totals above. Archive finalization overhead is outside the package-job timer.
