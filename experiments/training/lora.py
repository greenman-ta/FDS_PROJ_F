"""LoRA adapters on a frozen MiniPLE base (Track F run C).

Hu et al. 2021 (arXiv:2106.09685): W x + (alpha / r) B A x, with B = 0 at the start so
the adapted model initially equals the base. Adapters cover every attention and MLP
projection of the 18 blocks (Biderman et al. 2024, "LoRA Learns Less and Forgets
Less": attention-only adapters underperform in continued pretraining).

Base weights keep their original state-dict keys. Adapters add `<module>.lora_A` and
`<module>.lora_B`, so recovery checkpoints resume through the unchanged trainer.
Permanent checkpoints are merged back into the original keys and load into a plain
MiniPLE with strict=True.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
ADAPTER_SUFFIXES = (".lora_A", ".lora_B")


def validate_lora_settings(settings):
    """The declared adapter specification; anything else is refused before loading data."""
    if not isinstance(settings, dict):
        raise ValueError("config.lora must be a JSON object")
    rank, alpha = settings.get("rank"), settings.get("alpha")
    if type(rank) is not int or rank < 1:
        raise ValueError("lora.rank must be a positive integer")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("lora.alpha must be a positive finite number")
    if list(settings.get("targets", ())) != list(TARGETS):
        raise ValueError(f"lora.targets must be {list(TARGETS)}")
    if settings.get("optimizer") != "muon" or settings.get("frozen") != "all_base_parameters":
        raise ValueError("Run C trains only adapters with Muon on a fully frozen base")
    return settings


class LoRALinear(nn.Linear):
    """A bias-free Linear that shares the base weight Parameter and adds a low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        nn.Module.__init__(self)
        if base.bias is not None:
            raise ValueError("MiniPLE projections are bias-free")
        if rank >= min(base.in_features, base.out_features):
            raise ValueError("LoRA rank must be below both matrix dimensions")
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.register_parameter("bias", None)
        self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, **factory))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, **factory))
        # Same initialization as nn.Linear and PEFT's default for A.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return F.linear(x, self.weight) + update * self.scaling

    def extra_repr(self):
        return f"{super().extra_repr()}, rank={self.rank}, alpha={self.alpha}"


def inject_lora(model, *, rank, alpha, targets=TARGETS):
    """Freeze every base parameter, then wrap the target projections of each block."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    wrapped = []
    for index, block in enumerate(model.blocks):
        for target in targets:
            parent_name, name = target.split(".")
            parent = getattr(block, parent_name)
            base = getattr(parent, name)
            if type(base) is not nn.Linear:
                raise ValueError(f"Expected a plain Linear at blocks.{index}.{target}")
            adapter = LoRALinear(base, rank, alpha)
            setattr(parent, name, adapter)
            wrapped.append(f"blocks.{index}.{target}")
    return wrapped


def merge_state_dict(state, *, scaling):
    """Fold adapters into their base weights and drop adapter keys (exact in float64)."""
    merged = {key: value for key, value in state.items() if not key.endswith(ADAPTER_SUFFIXES)}
    prefixes = sorted(key[:-len(".lora_A")] for key in state if key.endswith(".lora_A"))
    if len(prefixes) != sum(key.endswith(".lora_B") for key in state):
        raise ValueError("Every adapter needs both A and B")
    for prefix in prefixes:
        weight = state[prefix + ".weight"]
        delta = state[prefix + ".lora_B"].double() @ state[prefix + ".lora_A"].double()
        merged[prefix + ".weight"] = (weight.double() + scaling * delta).to(weight.dtype)
    return merged


def adapter_state_dict(state):
    return {key: value.detach().cpu().clone() for key, value in state.items() if key.endswith(ADAPTER_SUFFIXES)}


def parameter_inventory(model):
    """Protocol counts: trainable, total during training, deployed after merging, adapters."""
    adapters = sum(p.numel() for name, p in model.named_parameters() if name.endswith(ADAPTER_SUFFIXES))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total_during_training": total, "adapter": adapters,
            "deployed_merged": total - adapters}
