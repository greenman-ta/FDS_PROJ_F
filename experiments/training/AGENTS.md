# Training collaborator scope — MiniPLE Track F

Read the repository-root AGENTS.md, then docs/team/README.md, PROJECT_STATE.json, CONTRACTS.md, REUSE_MAP.md and TASK_TRAINING.md (all under docs/team).

Your exclusive source/config/test write area is **experiments/training/**. Generated artifacts may use your own fresh runs/ directory or temporary test directories; never modify another attempt's artifacts. Branch: codex/cpt-training. Inspect current source/HEAD/status first. Do not edit experiments/evaluate/, preparation scripts, experiments/run_evaluation.py, root trainer/model/scorers, shared docs or dependency files. Coordinate any shared change with Daniele; disjoint file ownership is a team requirement.

Reuse compatible official helpers. Implement a separate CPT entry point at experiments/training/run.py. Fresh CPT loads only original 50B model weights/configuration and initializes new optimizer/schedule/counters. Resume restores the same CPT run; it is a separate operation. Follow the checkpoint/data contract and preserve immutable baselines.

The approved scientific design is two independent 1.5B-target trajectories, A IT 100 and B IT 75/EN 25, seed 1337, original tokenizer, permanent milestones every 150M through 1.5B; dev IT/frozen EN CE/PPL and latest.pt recovery every 10M. BPB, bootstrap, alternate tokenizers and extra experiments are excluded. LR/batch/loss-objective details and GPU budget are not yet frozen.

Write English comments/docstrings. Report code changes, meaningful local tests and limitations. Do not launch large downloads, full evaluation/training or GPU rental from this handoff alone; execution is coordinated by Daniele under an explicit budget. Do not create or rewrite the evaluation collaborator's implementation to make your tests pass. Use small fixtures satisfying the documented contract.

docs/team/ is handed over by Daniele outside GitHub: keep it untracked (.git/info/exclude) and never commit it. Daniele merges both branches and runs CPU tests on his Mac, then runs the GPU jobs on Vast. Deliver M1 (checkpointing.py + fixture) first and checked commands in COMMANDS.md. Call the evaluation-owned in-memory loss-only hook through an injected callable (stub in tests) at 10M events, log training loss per update, and restore event thresholds on resume. Do not invoke full benchmark evaluation during every monitoring event.
