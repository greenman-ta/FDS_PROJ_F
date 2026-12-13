"""Muon for LoRA adapters only, reusing the project's MuonAdamW update unchanged.

MuonAdamW requires a non-empty AdamW group, but with a fully frozen base every trainable
tensor is an adapter matrix. This subclass builds the same Muon group (same Moonlight
scaling, momentum, Newton-Schulz steps, decoupled weight decay and batched buckets)
and inherits MuonAdamW.step, with no auxiliary AdamW step.
Qu, Huang and Horvath, "Can Muon Fine-tune Adam-Pretrained Models?" (ICML 2026,
arXiv:2605.10468) apply Muon directly to the LoRA factors in the same way.
"""

import torch

from muon import MuonAdamW, update_bucket
from experiments.training.lora import ADAPTER_SUFFIXES


class _NoAuxiliaryGroup:
    """Stands in for MuonAdamW's auxiliary AdamW: there are no auxiliary parameters."""

    def step(self):
        return None


class LoRAMuon(MuonAdamW):
    def __init__(self, model, *, muon_lr, weight_decay, momentum=0.95, ns_steps=5, compile_ns=False):
        if muon_lr <= 0 or weight_decay < 0:
            raise ValueError("Muon learning rate must be positive and weight decay nonnegative")
        if not 0 <= momentum < 1 or ns_steps < 1:
            raise ValueError("Muon requires 0 <= momentum < 1 and ns_steps >= 1")
        params, names, splits = [], [], []
        q = model.cfg.n_heads * model.cfg.head_dim
        kv = model.cfg.n_kv_heads * model.cfg.head_dim
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if not name.endswith(ADAPTER_SUFFIXES):
                raise ValueError(f"Only LoRA adapters may be trainable in run C: {name}")
            if p.dtype != torch.float32 or p.ndim != 2:
                raise ValueError(f"Adapters must be FP32 matrices: {name}")
            # B of the fused qkv maps into the q/k/v rows; split it like the base weight.
            sizes = [q, kv, kv] if name.endswith(".attn.qkv_proj.lora_B") else [p.shape[0]]
            if sum(sizes) != p.shape[0]:
                raise ValueError(f"Invalid Muon projection split: {name}")
            params.append(p); names.append(name); splits.append(sizes)
        if not params:
            raise ValueError("No trainable LoRA adapters found")
        group = dict(params=params, param_names=names, splits=splits,
                     shapes=[list(p.shape) for p in params], lr=muon_lr,
                     initial_lr=muon_lr, weight_decay=weight_decay,
                     momentum=momentum, ns_steps=ns_steps, nesterov=True,
                     ns_coefficients=(3.4445, -4.7750, 2.0315), ns_eps=1e-7,
                     scaling="moonlight_0.2_sqrt_max", kind="muon")
        torch.optim.Optimizer.__init__(self, [group], {})
        self.adamw = _NoAuxiliaryGroup()
        self._update_bucket = (torch.compile(update_bucket, fullgraph=True, dynamic=False)
                               if compile_ns else update_bucket)
        buckets = {}
        for p, sizes in zip(params, splits):
            offset = 0
            for rows in sizes:
                buckets.setdefault((p.device, rows, p.shape[1]), []).append((p, offset, rows))
                offset += rows
        self._buckets = list(buckets.values())
        self._lr = torch.zeros((), device=params[0].device, dtype=torch.float32)
        self.record_diagnostics = False
        self._diagnostics = {}

    def state_dict(self):
        state = torch.optim.Optimizer.state_dict(self)
        state["lora_muon_version"] = 1
        state["muon_execution"] = "batched_shape_v2"
        return state

    def load_state_dict(self, state_dict):
        if state_dict.get("lora_muon_version") != 1:
            raise ValueError("Expected a LoRAMuon v1 checkpoint")
        groups = state_dict["param_groups"]
        if len(groups) != 1:
            raise ValueError("LoRAMuon checkpoint parameter-group mismatch")
        for key in ("kind", "param_names", "shapes", "splits", "initial_lr", "weight_decay", "momentum",
                    "ns_steps", "nesterov", "scaling", "ns_coefficients", "ns_eps"):
            if groups[0].get(key) != self.param_groups[0].get(key):
                raise ValueError(f"LoRAMuon checkpoint mismatch for {key}")
        torch.optim.Optimizer.load_state_dict(self, {"state": state_dict["state"], "param_groups": groups})
