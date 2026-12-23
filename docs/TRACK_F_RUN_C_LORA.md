# Track F run C: LoRA on run A's or B's configuration

Status: **exploratory, declared on 2026-12-13 before running**, after run A's results and
while run B was training. It is not part of the pre-registered protocol and changes nothing
in A, B, their criteria or the packaged `results/track_f/` bundle.

## Question

A and B differ only in the batch mixture (100% Italian versus 75% Italian / 25% English
replay). Run C copies one of them, chosen at launch, and changes one thing only: every base
parameter is frozen and only LoRA adapters train. The chosen run versus C measures
parameter-efficient adaptation with the same data; A versus B still measures English replay.
Biderman et al. 2024 ("LoRA Learns Less and Forgets Less", TMLR) report that in continued
pretraining LoRA learns less of the new domain and forgets less of the source domain than full
fine-tuning.

The source is a launch parameter, not part of the code: `--source run_a` or `--source run_b`,
or the environment variable `TRACK_F_RUN_C_SOURCE` (for example among the Vast instance's
environment variables). The experiment ID records it (`exp03_c_lora_r64_it100_s1337` or
`exp03_c_lora_r64_it75_en25_s1337`). Once run C has started, `runs/track_f/run_c_source.json`
fixes the source; a different source is refused.

## Specification

The machine-readable copy is `experiments/track_f/run_c.json`.

| Item | Value |
|---|---|
| Starting point | the same original 50B checkpoint, seed 1337 |
| Configuration | the chosen run's archived `resolved_config.json`, copied: data mixture and stream, 1.5B targets, schedule (5M warmup, 450M cooldown), micro-batch, update size, grad clip, monitoring, recovery and checkpoint intervals |
| Changed | `experiment_id`, and a `lora` block |
| Adapters | `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` in all 18 blocks; rank 64, alpha 128 (alpha = 2r, Biderman et al.), scale 2 |
| Initialization | A as `nn.Linear` (kaiming-uniform, PEFT default), B = 0: the step-0 model equals the original (Hu et al. 2021, arXiv:2106.09685) |
| Frozen | every base parameter, including embeddings/tied head, PLE tables and projections, norms |
| Optimizer | Muon on the adapters only, with the source run's Muon settings (identical in A and B): learning rate 8e-4, momentum 0.95, 5 Newton-Schulz steps, weight decay 0.1, Moonlight scaling. B of the fused qkv is orthogonalized per q/k/v block like the base weight. Muon on LoRA factors: Qu, Huang and Horváth 2026 (ICML, arXiv:2605.10468) |
| Parameters | trainable 11,501,568; total during training 157,997,584 (+7.85%, within ±10% of 146,496,016); deployed after merging 146,496,016, plus adapter files |

Base parameters excluded from adapters: the PLE gate/out projections and the PLE context
projection have a 64-wide side, so a rank-64 adapter would not be low rank.

## Implementation (new files only)

`experiments/training/run_lora.py` replaces four module-level functions of the unchanged
trainer before launch: model loading (freeze, then insert adapters after seeding), the
optimizer (`LoRAMuon`, which reuses `MuonAdamW`'s update), permanent checkpoint publication
and `best.pt` saving (both merged into the original weight keys, adapters saved next to
them). Recovery checkpoints keep base, adapters and optimizer state, so `--resume` uses the
trainer's own restore. Merged checkpoints let every existing evaluation tool run unchanged.

## Workflow

```bash
bash experiments/track_f/run_c_lora.sh --plan runs/track_f/full_plan.json --source run_b --dry-run
bash experiments/track_f/run_c_lora.sh --plan runs/track_f/full_plan.json --source run_b
# or: export TRACK_F_RUN_C_SOURCE=run_b, then omit --source
```

It waits for the Track F workflow lock and requires the completed `package` phase and the
frozen plan. It then:

1. Completes the post-hoc MultiBLiMP-ita phases for the original model, A and B. Phases the
   post-hoc script already ran are skipped, so the order does not depend on which waiting
   process gets the lock first.
2. Runs a 20M-target pilot of C with a deliberate interruption and resume.
3. Applies a gate declared here, before running. C stops unless all four checks pass:
   - resume demonstrated (at least 2 segments and replayed targets);
   - finite training and monitoring losses;
   - Italian dev CE at 20M below the original model's;
   - merged versus base-plus-adapters loss on fixed Italian dev tokens within 1e-4
     (fp32, TF32 off).
4. Trains C for 1.5B targets (4 attempts with resume, like A and B).
5. Runs the full evaluation suite at every benchmark milestone, the reserved Italian test,
   MultiBLiMP-ita at every milestone and the fixed-prompt demo.
6. Writes the A/B/C summary, then the package.

Every step is a ledger attempt (mode `run_c_lora`, or `posthoc_multiblimp` for step 1), so the
GPU time is recorded automatically. Completed steps are skipped on restart.

Results: `results/track_f/extra/run_c_lora/`
- `TECHNICAL_REPORT.md`, `summary.json`;
- `tables/`: losses at every checkpoint, the Italian gain versus English forgetting table,
  training curves, benchmarks, FAQ by prompt and MultiBLiMP-ita;
- `plots/`;
- `demo/`;
- the ledger snapshot, this declaration and `SHA256SUMS`.

Download: `runs/track_f/package/track_f_run_c.tar`, with the merged final checkpoint, its
adapters, configurations and evidence.

## Reporting rules and limits

- Compare A, B and C at the same CPT positions and report every milestone. Show the trade-off
  between Italian gain and English forgetting as curves, not single points.
- Single seed. One learning rate per method: the same Muon learning rate does not imply the
  same effective step on the weights. Liu, Wang and Zhang 2026 (arXiv:2605.06654) show that
  single-learning-rate comparisons of LoRA and full fine-tuning can reverse.
- MultiBLiMP-ita is post hoc for every run (`docs/TRACK_F_POSTHOC_MULTIBLIMP.md`).

## Post-run artifact availability — 14 December 2026

A packaging defect left Run C's per-attempt directories out of `track_f_run_c.tar`,
and the compute instance was destroyed before this was noticed, so Run C's raw
evaluation outputs were not retained. Aggregate results, training evidence and final
weights remain available, but the original benchmark predictions and standalone
Italian test record cannot be independently inspected. The packaging code was fixed
after the run; the reported results were produced at commit `33d6f33`. This is a post-run disclosure,
not a change to the declaration above. See [retained evidence and verification limits](TRACK_F_EVIDENCE_AVAILABILITY.md).
