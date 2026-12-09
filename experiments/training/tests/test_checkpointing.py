import json
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.training.checkpointing import (
    build_checkpoint_entry,
    save_checkpoint_atomically,
    write_checkpoint_registry,
)
from model import MiniPLE, MiniPLEConfig


class CheckpointingTest(unittest.TestCase):
    def test_registry_checkpoint_round_trip(self):
        config = MiniPLEConfig(
            n_layers=1,
            d_model=32,
            d_ff=64,
            n_heads=2,
            n_kv_heads=1,
            head_dim=16,
            attention_pattern="G",
            ple_dim=8,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        model = MiniPLE(config)
        metadata = {
            "requested_milestone_tokens": 4,
            "consumed_tokens": {"total": 4, "it": 3, "en": 1},
            "completed_optimizer_steps": 1,
        }
        payload = {
            "model": model.state_dict(),
            "model_config": asdict(config),
            "step": 0,
            "schedule": {"tokens_per_step": 4},
            "cpt_metadata": metadata,
        }

        with TemporaryDirectory() as folder:
            run_dir = Path(folder)
            path = run_dir / "checkpoints" / "tokens_000000000004.pt"
            save_checkpoint_atomically(path, payload)
            entry = build_checkpoint_entry(run_dir, path, metadata, is_final=False)
            write_checkpoint_registry(run_dir, {
                "schema_version": 1,
                "experiment_id": "smoke_m1",
                "run_id": "smoke_m1_test",
                "checkpoints": [entry],
            })

            registry = json.loads(
                (run_dir / "checkpoints.json").read_text(encoding="utf-8")
            )
            record = registry["checkpoints"][0]
            saved_path = run_dir / record["path"]
            self.assertEqual(saved_path, path)
            self.assertEqual(record["sha256"], sha256(saved_path.read_bytes()).hexdigest())

            saved = torch.load(saved_path, map_location="cpu", weights_only=True)
            self.assertEqual(record["consumed_tokens"], saved["cpt_metadata"]["consumed_tokens"])
            self.assertEqual(record["completed_optimizer_steps"], saved["step"] + 1)

            restored = MiniPLE(MiniPLEConfig.from_checkpoint(saved["model_config"]))
            restored.load_state_dict(saved["model"], strict=True)
            for name, weights in restored.state_dict().items():
                torch.testing.assert_close(weights, payload["model"][name], rtol=0, atol=0)