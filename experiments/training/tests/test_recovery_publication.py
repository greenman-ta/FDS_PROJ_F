"""Check that a restart preserves previously published training results."""

import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiments.training import run as trainer


@dataclass
class FixtureConfig:
    architecture_version: int = 2


class PublicationRecoveryTest(unittest.TestCase):
    def test_replay_preserves_published_validation_and_checkpoints(self):
        model = torch.nn.Linear(1, 1)
        model.cfg = FixtureConfig()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        counts = {"total": 8, "it": 8, "en": 0}
        update = {
            "loss": 3.0,
            "consumed_tokens": counts,
            "completed_optimizer_steps": 2,
            "events": {
                "monitoring": True,
                "permanent": True,
                "recovery": True,
                "is_final": True,
            },
        }
        config = {
            "final_budget": 8,
            "max_update_targets": 4,
            "include_english": False,
            "grad_clip": 1.0,
            "recovery_interval": 4,
            "monitoring_interval": 4,
            "permanent_interval": 8,
            "warmup_targets": 0,
            "cooldown_targets": 0,
        }

        def monitor(model, **kwargs):
            return {"it": {"loss": 1.5}, "en": {"loss": 3.0}}

        with TemporaryDirectory() as folder:
            run_dir = Path(folder)
            launch_args = {
                "run_dir": run_dir,
                "config": config,
                "run_metadata": {"experiment_id": "cpu_replay", "run_id": run_dir.name},
                "monitoring_inputs": {
                    "english_data_dir": run_dir,
                    "italian_data_dir": run_dir,
                    "protocol": {},
                },
                "initial_counts": {"total": 4, "it": 4, "en": 0},
                "completed_steps": 1,
            }

            # Replay the same deterministic update to test publication separately
            # from the numerical optimizer loop.
            with patch.object(trainer, "iter_training_updates", return_value=iter([update])):
                with patch.object(
                    trainer, "save_recovery_checkpoint", side_effect=InterruptedError
                ):
                    with self.assertRaises(InterruptedError):
                        trainer.execute_training(model, optimizer, {}, monitor=monitor, **launch_args)

            best = run_dir / "checkpoints" / "best.pt"
            permanent = run_dir / "checkpoints" / "tokens_000000000008.pt"
            registry = run_dir / "checkpoints.json"
            original = {path: path.read_bytes() for path in (best, permanent, registry)}

            with patch.object(trainer, "iter_training_updates", return_value=iter([update])):
                with patch.object(trainer, "collect_monitoring_event") as evaluate:
                    trainer.execute_training(model, optimizer, {}, monitor=monitor, **launch_args)
                    evaluate.assert_not_called()

            for path, contents in original.items():
                self.assertEqual(path.read_bytes(), contents)
            log = (run_dir / "training.jsonl").read_text(encoding="utf-8")
            self.assertEqual(
                [json.loads(line)["event"] for line in log.splitlines()
                 if json.loads(line)["event"] != "checkpoint"],
                ["train", "validation", "train_replay"],
            )
            latest = torch.load(
                run_dir / "checkpoints" / "latest.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(latest["cpt_metadata"]["consumed_tokens"], counts)
