"""Exercise CUDA compilation routing on CPU without invoking Dynamo or CUDA."""

import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.training import run as trainer


@dataclass
class FixtureConfig:
    architecture_version: int = 2


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = FixtureConfig()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, inputs, targets):
        return (self.linear(inputs) - targets).square().mean()


class CompiledWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self._orig_mod = model

    def forward(self, *args):
        return self._orig_mod(*args)


class CompileTest(unittest.TestCase):
    def test_only_training_uses_wrapper_and_checkpoints_keep_raw_keys(self):
        for device_type in ("cuda", "cpu"):
            with self.subTest(device=device_type), TemporaryDirectory() as folder:
                run_dir = Path(folder)
                model = TinyModel()
                wrapper = CompiledWrapper(model)
                self.assertTrue(all(k.startswith("_orig_mod.") for k in wrapper.state_dict()))
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                optimizer.param_groups[0]["kind"] = "adamw"
                loader = SimpleNamespace(pos=0)
                loader.state_dict = lambda: {"pos": loader.pos}
                config = dict(final_budget=4, max_update_targets=4, include_english=False,
                              grad_clip=1.0, recovery_interval=4, monitoring_interval=4,
                              permanent_interval=4, warmup_targets=0, cooldown_targets=0)

                def read_batches(loaders, plan):
                    loaders["it"].pos += plan["it"]
                    return [(torch.ones(4, 1), torch.zeros(4, 1))]

                original_update = trainer.train_update

                def cpu_update(training_model, *args, **kwargs):
                    self.assertIs(training_model, wrapper if device_type == "cuda" else model)
                    kwargs["device"] = torch.device("cpu")
                    return original_update(training_model, *args, **kwargs)

                def monitor(monitored_model, **kwargs):
                    self.assertIs(monitored_model, model)
                    return {"it": {"loss": 1.5}, "en": {"loss": 3.0}}

                # The CUDA branch is selected, but all tensors and arithmetic stay on CPU.
                with (
                    patch.object(trainer, "compile_training_model", return_value=wrapper) as compile_model,
                    patch.object(trainer, "execution_segment", return_value=nullcontext(("test", perf_counter()))),
                    patch.object(trainer, "memory_peaks", return_value={}),
                    patch.object(trainer, "read_planned_batches", side_effect=read_batches),
                    patch.object(trainer, "train_update", side_effect=cpu_update) as update,
                ):
                    trainer.execute_training(
                        model, optimizer, {"it": loader}, run_dir=run_dir, config=config,
                        run_metadata={"experiment_id": "compile_fixture", "run_id": run_dir.name},
                        monitor=monitor, monitoring_inputs=dict(english_data_dir=run_dir,
                                                               italian_data_dir=run_dir, protocol={}),
                        initial_counts={"total": 0, "it": 0, "en": 0}, completed_steps=0,
                        device=torch.device(device_type),
                    )
                update.assert_called_once()
                if device_type == "cuda":
                    compile_model.assert_called_once_with(model, trainer.COMPILE_MODE)
                else:
                    compile_model.assert_not_called()
                for name in ("best.pt", "latest.pt", "tokens_000000000004.pt"):
                    saved = torch.load(run_dir / "checkpoints" / name, map_location="cpu", weights_only=False)
                    self.assertEqual(set(saved["model"]), set(model.state_dict()))
                    self.assertFalse(any(k.startswith("_orig_mod.") for k in saved["model"]))
                    TinyModel().load_state_dict(saved["model"], strict=True)
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(saved["model"][key], value)

    def test_muon_compilation_is_enabled_only_on_cuda(self):
        config = {"optimizer": dict(lr=0.0006, muon_lr=0.0008, weight_decay=0.1,
                                    beta1=0.9, beta2=0.95, muon_momentum=0.95, muon_ns_steps=5)}
        model = TinyModel()
        for device_type in ("cpu", "cuda"):
            with self.subTest(device=device_type), patch("train.make_optimizer") as make_optimizer:
                device = torch.device(device_type)
                trainer.build_training_optimizer(model, config, device)
                args = make_optimizer.call_args.args
                self.assertIs(args[0], model)
                self.assertEqual(args[1].compile, device_type == "cuda")
                self.assertEqual(args[2], device)
