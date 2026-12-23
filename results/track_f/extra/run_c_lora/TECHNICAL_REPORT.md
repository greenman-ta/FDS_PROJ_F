# Track F run C: LoRA on run B's configuration (exploratory)

Declared before running in [TRACK_F_RUN_C_LORA.md](TRACK_F_RUN_C_LORA.md). Source chosen at launch: `--source run_b`. Run C equals run B except that every base parameter is frozen and only LoRA adapters train. Single seed, single learning rate per method: descriptive evidence, not a pre-registered result.

## Final checkpoints (1.5B CPT targets)

| Model | IT dev CE | EN CE | IT test CE | MultiBLiMP-ita acc |
|---|---:|---:|---:|---:|
| Original 50B model | 4.1749 | 2.7995 | 4.1600 | 0.5722 |
| A: IT 100%, full | 1.8422 | 4.3196 | 1.8536 | 0.9530 |
| B: IT 75% / EN 25%, full | 1.8776 | 3.0903 | 1.8882 | 0.9517 |
| C: IT 75% / EN 25%, LoRA r64 (B's config) | 2.2397 | 2.9553 | 2.2443 | 0.8896 |

## Parameters of run C

Trainable (adapters): 11,501,568. Total during training: 157,997,584 (within ±10% of 146,496,016: yes). Deployed after merging: 146,496,016. Adapter files: `runs/track_f/training/run_c/checkpoints/adapters/`.

## Cost and throughput

The final ledger records 6.709 allocated GPU-hours for the complete Run C workflow, including summary generation and packaging (6.698 before these steps). The separate post-hoc MultiBLiMP workflow used 0.173 GPU-hours.

| Run | CPT + replayed targets / loop second | Peak allocated GiB |
|---|---:|---:|
| A: IT 100%, full | 70,591 | 19.247762203216553 |
| B: IT 75% / EN 25%, full | 70,043 | 19.247762203216553 |
| C: IT 75% / EN 25%, LoRA r64 (B's config) | 80,393 | 17.822720527648926 |

## Pilot gate

```json
{
  "resume_demonstrated": true,
  "finite_losses": true,
  "italian_dev_below_original": true,
  "merged_equals_adapted": true
}
```

## Figures

![curve_en_ce](plots/curve_en_ce.png)
![curve_it_ce](plots/curve_it_ce.png)
![it_gain_vs_en_forgetting](plots/it_gain_vs_en_forgetting.png)
![multiblimp_acc](plots/multiblimp_acc.png)
![multiblimp_acc_norm](plots/multiblimp_acc_norm.png)

Benchmark bar charts: `plots/benchmarks/`. Tables: `tables/`.

## Limits

- Added after run A's results; exploratory and single seed.
- One learning rate per method (Muon 8e-4 for full CPT and for adapters). The same number is not the same effective step on the weights; Liu, Wang and Zhang 2026 (arXiv:2605.06654) show single-learning-rate comparisons of LoRA and full fine-tuning can reverse. Read the full curves, not one point.
- MultiBLiMP-ita is post hoc for every run (docs/TRACK_F_POSTHOC_MULTIBLIMP.md).
