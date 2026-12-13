"""Track F run C: the unchanged CPT trainer with a frozen base and LoRA adapters.

`experiments.training.run` calls four module-level functions that this entry point
replaces before launching; everything else (data, schedule, monitoring, recovery,
registry, timing) is the trainer itself:

- load_initial_model: verify and load the base, freeze it, insert adapters (after seeding)
- build_training_optimizer: Muon over adapters only, with the run's Muon settings
- publish_permanent_checkpoint: publish merged weights in the original format,
  plus the adapter tensors next to them
- save_checkpoint_atomically (used by run.py only for best.pt): save merged weights

Recovery checkpoints (latest.pt) keep base + adapters + optimizer state unmerged, so
`--resume` works through the trainer's own restore path.
"""

import argparse
import json
from pathlib import Path

from validation_reference import sha256_file
from experiments.training import run as trainer
from experiments.training.lora import (adapter_state_dict, inject_lora, merge_state_dict,
                                       parameter_inventory, validate_lora_settings)
from experiments.training.lora_muon import LoRAMuon


def merged_payload(payload, settings):
    return {**payload, "model": merge_state_dict(payload["model"], scaling=settings["alpha"] / settings["rank"])}


def install(settings, config):
    """Replace the four trainer hooks for one process; returns the originals for tests."""
    validate_lora_settings(settings)
    originals = {name: getattr(trainer, name) for name in
                 ("load_initial_model", "build_training_optimizer", "publish_permanent_checkpoint",
                  "save_checkpoint_atomically")}
    load_base, publish, save = (originals[name] for name in
                                ("load_initial_model", "publish_permanent_checkpoint", "save_checkpoint_atomically"))

    def load_initial_model(path, *, expected_sha256):
        model = load_base(path, expected_sha256=expected_sha256)
        inject_lora(model, rank=settings["rank"], alpha=settings["alpha"])
        print("LoRA parameter inventory:", json.dumps(parameter_inventory(model)), flush=True)
        return model

    def build_training_optimizer(model, run_config, device):
        options = run_config["optimizer"]
        optimizer = LoRAMuon(model, muon_lr=options["muon_lr"], weight_decay=options["weight_decay"],
                             momentum=options["muon_momentum"], ns_steps=options["muon_ns_steps"],
                             compile_ns=device.type == "cuda")
        group = optimizer.param_groups[0]
        print(f"optimizer muon (LoRA only): {sum(p.numel() for p in group['params']):,} parameters; "
              f"peak_lr={group['initial_lr']}; decay={group['weight_decay']}", flush=True)
        return optimizer

    def publish_permanent_checkpoint(run_dir, payload, *, is_final):
        path = publish(run_dir, merged_payload(payload, settings), is_final=is_final)
        adapters = Path(run_dir) / "checkpoints" / "adapters"
        adapters.mkdir(parents=True, exist_ok=True)
        merged_sha256 = sha256_file(path)
        save(adapters / Path(path).name, {
            "adapters": adapter_state_dict(payload["model"]), "lora": settings,
            "base_checkpoint_sha256": config["base_checkpoint_sha256"],
            "merged_checkpoint": Path(path).name, "merged_checkpoint_sha256": merged_sha256,
            "cpt_metadata": payload["cpt_metadata"]})
        return path

    def save_checkpoint_atomically(path, payload):
        return save(path, merged_payload(payload, settings))

    trainer.load_initial_model = load_initial_model
    trainer.build_training_optimizer = build_training_optimizer
    trainer.publish_permanent_checkpoint = publish_permanent_checkpoint
    trainer.save_checkpoint_atomically = save_checkpoint_atomically
    return originals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="Start a fresh run")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Resume a trusted local run")
    parser.add_argument("--run-dir", type=Path, help="Output directory for a fresh run")
    args = parser.parse_args()
    if args.config is not None:
        if args.run_dir is None:
            parser.error("--config requires --run-dir")
        config = trainer.load_training_config(args.config)
        install(config.get("lora"), config)
        trainer.launch_fresh_run(config, args.run_dir)
    else:
        if args.run_dir is not None:
            parser.error("--run-dir is only valid with --config")
        config = trainer.load_training_config(args.resume / "resolved_config.json")
        install(config.get("lora"), config)
        trainer.launch_resume_run(args.resume)


if __name__ == "__main__":
    main()
