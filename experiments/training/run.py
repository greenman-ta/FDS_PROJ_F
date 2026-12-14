"""Training loop for MiniPLE continued pretraining."""

import random
import subprocess
from contextlib import contextmanager
from time import perf_counter
from datetime import datetime, timezone
from experiments.training.runtime import environment_record, memory_peaks
from uuid import uuid4

import numpy as np

from experiments.training.initialization import load_initial_model
from validation_reference import sha256_file
from experiments.training.data import BoundedTokenLoader, validate_training_file
import math
from types import SimpleNamespace
import argparse
import json
import torch
from experiments.training.checkpointing import (
    build_checkpoint_payload,
    publish_permanent_checkpoint,
    restore_recovery_checkpoint,
    save_checkpoint_atomically,
    save_recovery_checkpoint,
)
from pathlib import Path

from train import autocast_context, choose_device, choose_dtype, compile_training_model


COMPILE_MODE = "max-autotune-no-cudagraphs"


def train_update(
    model, optimizer, batches, *, grad_clip: float,
    device=None, dtype=torch.float32, scaler=None,
) -> tuple[float, int]:
    """Apply one optimizer update and return mean loss and targets processed."""
    target_count = sum(targets.numel() for _, targets in batches)
    if target_count == 0:
        raise ValueError("An optimizer update needs at least one target")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    if device is None:
        device = next(model.parameters()).device

    for inputs, targets in batches:
        weight = targets.numel() / target_count
        with autocast_context(device, dtype):
            loss = model(inputs, targets)
            weighted_loss = loss * weight
        if not torch.isfinite(loss).item():
            raise ValueError("Training loss is not finite")

        if scaler is None:
            weighted_loss.backward()
        else:
            scaler.scale(weighted_loss).backward()
        total_loss += weighted_loss.detach().item()

    if scaler is not None:
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip,
        foreach=(device.type == "cuda"), error_if_nonfinite=True,
    )
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return total_loss, target_count

def plan_update_targets(
    *,
    consumed: int,
    stop_at: int,
    max_update_targets: int,
    include_english: bool,
) -> dict[str, int]:
    """Plan one update without crossing the supplied token boundary."""
    if not 0 <= consumed < stop_at:
        raise ValueError("Expected 0 <= consumed < stop_at")
    if max_update_targets <= 0:
        raise ValueError("max_update_targets must be positive")

    total = min(max_update_targets, stop_at - consumed)
    english = 0
    if include_english:
        english = (consumed + total) // 4 - consumed // 4

    return {"it": total - english, "en": english}


def read_planned_batches(loaders, planned_targets: dict[str, int]):
    """Read exactly the planned Italian and English targets for one update."""
    batches = []

    for language in ("it", "en"):
        remaining = planned_targets[language]
        if remaining == 0:
            continue

        loader = loaders[language]
        full_rows, remainder = divmod(remaining, loader.seq_len)

        while full_rows:
            rows = min(full_rows, loader.batch_size)
            batches.append(loader.next_batch(batch_size=rows))
            full_rows -= rows

        if remainder:
            batches.append(loader.next_short_sequence(remainder))

    return batches


def run_planned_update(
    model,
    optimizer,
    loaders,
    planned_targets: dict[str, int],
    *,
    grad_clip: float,
    device=None,
    dtype=torch.float32,
    scaler=None,
) -> tuple[float, dict[str, int]]:
    """Read one update's batches, verify their counts, and train."""
    start_positions = {
        language: loader.pos for language, loader in loaders.items()
    }
    batches = read_planned_batches(loaders, planned_targets)

    actual = {"it": 0, "en": 0}
    for language, loader in loaders.items():
        actual[language] = loader.pos - start_positions[language]

    if actual != planned_targets:
        raise RuntimeError(f"Planned {planned_targets} targets but read {actual}")

    total = sum(actual.values())
    batch_total = sum(targets.numel() for _, targets in batches)
    if batch_total != total:
        raise RuntimeError(f"Loaders advanced by {total} but returned {batch_total} targets")

    loss, _ = train_update(
        model, optimizer, batches, grad_clip=grad_clip,
        device=device, dtype=dtype, scaler=scaler,
    )
    return loss, {"total": total, **actual}


def next_event_boundary(
    consumed: int,
    final_budget: int,
    intervals: tuple[int, ...],
) -> int:
    """Find the next scheduled event or the end of the training budget."""
    if not 0 <= consumed < final_budget:
        raise ValueError("Expected 0 <= consumed < final_budget")
    if any(interval <= 0 for interval in intervals):
        raise ValueError("Event intervals must be positive")

    next_targets = [
        (consumed // interval + 1) * interval for interval in intervals
    ]
    return min([final_budget, *next_targets])


def events_due(
    consumed: int,
    final_budget: int,
    *,
    recovery_interval: int,
    monitoring_interval: int,
    permanent_interval: int,
) -> dict[str, bool]:
    """Identify which actions are due after a completed update."""
    is_final = consumed == final_budget
    return {
        "recovery": is_final or consumed % recovery_interval == 0,
        "monitoring": is_final or consumed % monitoring_interval == 0,
        "permanent": is_final or consumed % permanent_interval == 0,
        "is_final": is_final,
    }


def iter_training_updates(
    model,
    optimizer,
    loaders,
    *,
    final_budget: int,
    max_update_targets: int,
    include_english: bool,
    grad_clip: float,
    recovery_interval: int,
    monitoring_interval: int,
    permanent_interval: int,
    initial_counts: dict[str, int],
    completed_steps: int,    warmup_targets: int = 0,
    cooldown_targets: int = 0,
    device=None,
    dtype=torch.float32,
    scaler=None,
):
    """Run updates and yield the cumulative counts and due events after each."""
    counts = dict(initial_counts)
    intervals = (recovery_interval, monitoring_interval, permanent_interval)

    while counts["total"] < final_budget:
        boundary = next_event_boundary(counts["total"], final_budget, intervals)
        plan = plan_update_targets(
            consumed=counts["total"],
            stop_at=boundary,
            max_update_targets=max_update_targets,
            include_english=include_english,
        )

        multiplier = learning_rate_multiplier(
            counts["total"],
            final_budget,
            warmup_targets=warmup_targets,
            cooldown_targets=cooldown_targets,
        )
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            group["lr"] = group["initial_lr"] * multiplier

        lr_by_group = {
            group["kind"]: float(group["lr"]) for group in optimizer.param_groups
        }
        loss, actual = run_planned_update(
            model, optimizer, loaders, plan, grad_clip=grad_clip,
            device=device, dtype=dtype, scaler=scaler,
        )
        for field in ("total", "it", "en"):
            counts[field] += actual[field]
        completed_steps += 1

        yield {
            "loss": loss,
            "lr_by_group": lr_by_group,
            "consumed_tokens": dict(counts),
            "completed_optimizer_steps": completed_steps,
            "events": events_due(
                counts["total"],
                final_budget,
                recovery_interval=recovery_interval,
                monitoring_interval=monitoring_interval,
                permanent_interval=permanent_interval,
            ),
        }


def collect_monitoring_event(
    model,
    update: dict,
    *,
    monitor,
    english_data_dir,
    italian_data_dir,
    protocol: dict,
) -> dict:
    """Evaluate the current model and attach the training position."""
    import math

    timing_device = next(model.parameters()).device
    if timing_device.type == "cuda":
        torch.cuda.synchronize(timing_device)
    monitoring_started = perf_counter()
    results = monitor(
        model,
        english_data_dir=english_data_dir,
        italian_data_dir=italian_data_dir,
        protocol=protocol,
    )
    if timing_device.type == "cuda":
        torch.cuda.synchronize(timing_device)
    monitor_seconds = perf_counter() - monitoring_started
    for language in ("it", "en"):
        if not math.isfinite(results[language]["loss"]):
            raise ValueError(f"{language} monitoring loss is not finite")

    return {
        "event": "validation",
        "monitor_seconds": monitor_seconds,
        "consumed_tokens": dict(update["consumed_tokens"]),
        "completed_optimizer_steps": update["completed_optimizer_steps"],
        "it": results["it"],
        "en": results["en"],
    }


def recovery_thresholds(total: int, config: dict) -> dict:
    """Return the next thresholds for a run with a fixed token schedule."""
    final = config["final_budget"]
    thresholds = {}
    for event in ("recovery", "monitoring", "permanent"):
        interval = config[f"{event}_interval"]
        thresholds[f"next_{event}_tokens"] = (
            min((total // interval + 1) * interval, final) if total < final else None
        )
    return thresholds


def handle_training_update(
    update: dict,
    *,
    model,
    optimizer,
    loaders,
    run_dir,
    run_metadata: dict,
    resolved_config: dict,
    log_event,
    monitor,
    monitoring_inputs: dict,
    scaler=None,
    best_dev: dict | None = None,
    published_validation: dict | None = None,
) -> None:
    """Log an update and perform the actions due at its token count."""
    run_id = run_metadata["run_id"]
    log_event({**update, "event": "train", "run_id": run_id})

    events = update["events"]
    total = update["consumed_tokens"]["total"]

    if events["monitoring"]:
        if published_validation is None:
            validation = collect_monitoring_event(
                model, update, monitor=monitor, **monitoring_inputs
            )
        else:
            validation = published_validation
            for key, expected in (
                ("run_id", run_id),
                ("consumed_tokens", update["consumed_tokens"]),
                ("completed_optimizer_steps", update["completed_optimizer_steps"]),
            ):
                if validation[key] != expected:
                    raise ValueError(f"Published validation disagrees on {key}")
        if best_dev is not None:
            loss = validation["it"]["loss"]
            if best_dev["loss"] is None or loss < best_dev["loss"]:
                best_payload = build_checkpoint_payload(
                    model,
                    update,
                    tokens_per_step=resolved_config["max_update_targets"],
                    run_metadata=run_metadata,
                    requested_milestone_tokens=None,
                )
                best_payload["cpt_metadata"]["it_dev_loss"] = loss
                save_checkpoint_atomically(run_dir / "checkpoints" / "best.pt", best_payload)
                best_dev["loss"] = loss
        if published_validation is None:
            log_event({**validation, "run_id": run_id})

    if events["permanent"] or events["recovery"]:
        checkpoint_started = perf_counter()
        payload = build_checkpoint_payload(
            model,
            update,
            tokens_per_step=resolved_config["max_update_targets"],
            run_metadata=run_metadata,
            requested_milestone_tokens=total if events["permanent"] else None,
        )

        if events["permanent"]:
            publish_permanent_checkpoint(run_dir, payload, is_final=events["is_final"])

        if events["recovery"]:
            recovery_payload = {
                **payload,
                "cpt_metadata": {
                    **payload["cpt_metadata"],
                    "requested_milestone_tokens": None,
                },
            }
            next_events = recovery_thresholds(total, resolved_config)
            save_recovery_checkpoint(
                run_dir,
                recovery_payload,
                optimizer=optimizer,
                loaders=loaders,
                resolved_config=resolved_config,
                event_state=next_events,
                scaler=scaler,
            )
        log_event({"event": "checkpoint", "run_id": run_id,
                   "consumed_tokens": dict(update["consumed_tokens"]),
                   "completed_optimizer_steps": update["completed_optimizer_steps"],
                   "permanent": events["permanent"], "recovery": events["recovery"],
                   "checkpoint_seconds": perf_counter() - checkpoint_started})


def load_training_config(path: Path) -> dict:
    """Validate configuration values before opening model or data files."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a JSON object")

    for key in (
        "experiment_id", "base_checkpoint", "base_checkpoint_sha256",
        "corpus_dir", "english_data_dir", "evaluation_protocol", "device",
        "dtype", "attn_backend", "loss_backend", "training_objective",
    ):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"{key} must be a non-empty string without surrounding whitespace")

    digest = config["base_checkpoint_sha256"]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("base_checkpoint_sha256 must be a lowercase SHA-256 digest")

    for key in (
        "inherited_training_tokens", "final_budget", "micro_batch_size",
        "max_update_targets", "recovery_interval", "monitoring_interval",
        "permanent_interval",
    ):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")

    for key in ("seed", "warmup_targets", "cooldown_targets"):
        value = config.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["seed"] >= 2**32:
        raise ValueError("seed must fit NumPy's unsigned 32-bit seed range")
    if config["warmup_targets"] + config["cooldown_targets"] > config["final_budget"]:
        raise ValueError("warmup_targets + cooldown_targets exceeds final_budget")
    if type(config.get("include_english")) is not bool:
        raise ValueError("include_english must be true or false")

    device_name, separator, index = config["device"].partition(":")
    if config["device"] == "cpu":
        runtime = ("fp32", "sdpa", "chunked")
    elif device_name == "cuda" and (
        not separator or (index.isascii() and index.isdecimal())
    ):
        runtime = ("bf16", "flash", "liger")
    else:
        raise ValueError("device must be cpu, cuda, or cuda:<index>")
    for key, expected in zip(("dtype", "attn_backend", "loss_backend"), runtime):
        if config[key] != expected:
            raise ValueError(f"{device_name} CPT requires {key}={expected!r}")
    if config["training_objective"] != "full_vocabulary":
        raise ValueError("The CPT trainer currently supports training_objective='full_vocabulary'")

    grad_clip = config.get("grad_clip")
    if type(grad_clip) not in (int, float) or not 0 < grad_clip < float("inf"):
        raise ValueError("grad_clip must be a positive finite number")

    settings = config.get("optimizer")
    if not isinstance(settings, dict):
        raise ValueError("optimizer must be a JSON object")
    for key in ("lr", "muon_lr", "weight_decay", "beta1", "beta2", "muon_momentum"):
        value = settings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"optimizer.{key} must be a finite number")
    for key in ("lr", "muon_lr"):
        if settings[key] <= 0:
            raise ValueError(f"optimizer.{key} must be positive")
    if settings["weight_decay"] < 0:
        raise ValueError("optimizer.weight_decay must be nonnegative")
    for key in ("beta1", "beta2", "muon_momentum"):
        if not 0 <= settings[key] < 1:
            raise ValueError(f"optimizer.{key} must be in [0, 1)")
    if type(settings.get("muon_ns_steps")) is not int or settings["muon_ns_steps"] < 1:
        raise ValueError("optimizer.muon_ns_steps must be a positive integer")

    return config


def build_training_optimizer(model, config: dict, device: torch.device):
    """Build the project optimizer from explicit run settings."""
    from train import make_optimizer

    settings = config.get("optimizer")
    if not isinstance(settings, dict):
        raise ValueError("config.optimizer must be a JSON object")

    for name in ("lr", "muon_lr", "weight_decay", "beta1", "beta2", "muon_momentum"):
        value = settings.get(name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"optimizer.{name} must be a finite number")

    if settings["lr"] <= 0 or settings["muon_lr"] <= 0:
        raise ValueError("Both optimizer learning rates must be positive")
    if settings["weight_decay"] < 0:
        raise ValueError("optimizer.weight_decay must be nonnegative")
    for name in ("beta1", "beta2", "muon_momentum"):
        if not 0 <= settings[name] < 1:
            raise ValueError(f"optimizer.{name} must be in [0, 1)")

    ns_steps = settings.get("muon_ns_steps")
    if type(ns_steps) is not int or ns_steps < 1:
        raise ValueError("optimizer.muon_ns_steps must be a positive integer")

    args = SimpleNamespace(
        lr=settings["lr"],
        muon_lr=settings["muon_lr"],
        weight_decay=settings["weight_decay"],
        beta1=settings["beta1"],
        beta2=settings["beta2"],
        muon_momentum=settings["muon_momentum"],
        muon_ns_steps=ns_steps,
        compile=device.type == "cuda",
    )
    return make_optimizer(model, args, device)

def learning_rate_multiplier(
    consumed: int,
    final_budget: int,
    *,
    warmup_targets: int,
    cooldown_targets: int,
) -> float:
    """Return the learning-rate factor at the start of an update."""
    if not 0 <= consumed < final_budget:
        raise ValueError("Expected 0 <= consumed < final_budget")
    if min(warmup_targets, cooldown_targets) < 0:
        raise ValueError("Warmup and cooldown must be nonnegative")
    if warmup_targets + cooldown_targets > final_budget:
        raise ValueError("Warmup and cooldown cannot overlap")

    if consumed < warmup_targets:
        return (consumed + 1) / warmup_targets
    if cooldown_targets and consumed >= final_budget - cooldown_targets:
        return (final_budget - consumed) / cooldown_targets
    return 1.0

@contextmanager
def execution_segment(run_dir: Path, run_metadata: dict, device, start_targets: int):
    """Record wall time for one process's training-loop execution."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_peaks = memory_peaks(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    segment_id = uuid4().hex
    common = {
        "run_id": run_metadata["run_id"],
        "segment_id": segment_id,
        "scope": "training_loop_including_monitoring_and_checkpointing",
        "start_targets": start_targets,
    }

    with (run_dir / "execution.jsonl").open("a", encoding="utf-8") as log:
        def write_event(event, **fields):
            log.write(json.dumps({**common, "event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}, allow_nan=False) + "\n")
            log.flush()

        write_event(
            "segment_start",
            elapsed_seconds=0.0,
            runtime=run_metadata.get("runtime", {"device": str(device)}),
            code_revision=run_metadata.get("code_revision"),
            environment=environment_record(device, run_dir),
            setup_peaks=setup_peaks,
            **memory_peaks(device),
        )
        status = "interrupted"
        try:
            yield segment_id, started
            status = "completed"
        finally:
            try:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            except Exception:
                write_event(
                    "segment_end", status="cuda_sync_failed",
                    elapsed_seconds=perf_counter() - started,
                    **memory_peaks(device),
                )
                if status == "completed":
                    raise
            else:
                write_event(
                    "segment_end", status=status,
                    elapsed_seconds=perf_counter() - started,
                    **memory_peaks(device),
                )


def execute_training(
    model,
    optimizer,
    loaders,
    *,
    run_dir: Path,
    config: dict,
    run_metadata: dict,
    monitor,
    monitoring_inputs: dict,
    initial_counts: dict[str, int],
    completed_steps: int,
    device=None,
    dtype=torch.float32,
    scaler=None,
) -> None:
    """Run training and persist update and validation records."""
    loop_fields = (
        "final_budget",
        "max_update_targets",
        "include_english",
        "grad_clip",
        "recovery_interval",
        "monitoring_interval",
        "permanent_interval",
        "warmup_targets",
        "cooldown_targets",
    )
    loop_config = {field: config[field] for field in loop_fields}

    best_dev = {"loss": None}
    best_path = run_dir / "checkpoints" / "best.pt"
    if best_path.exists():
        saved_best = torch.load(best_path, map_location="cpu", weights_only=True)
        metadata = saved_best["cpt_metadata"]
        for key, expected in run_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(f"Best checkpoint metadata mismatch for {key}")
        loss = metadata["it_dev_loss"]
        if not math.isfinite(loss):
            raise ValueError("Saved best Italian dev loss is not finite")
        best_dev["loss"] = loss
        del saved_best

    log_path = run_dir / "training.jsonl"
    published_validations = {}
    logged_train_steps = set()
    if log_path.is_file():
        with log_path.open(encoding="utf-8") as previous_log:
            for line in previous_log:
                record = json.loads(line)
                if record["run_id"] != run_metadata["run_id"]:
                    raise ValueError("Training log contains a record from another run")
                if record["event"] == "validation":
                    total = record["consumed_tokens"]["total"]
                    if total in published_validations:
                        raise ValueError(f"Duplicate validation at {total} targets")
                    published_validations[total] = record
                elif record["event"] == "train":
                    logged_train_steps.add(record["completed_optimizer_steps"])

    timing_device = device if device is not None else next(model.parameters()).device
    with (
        execution_segment(
            run_dir, run_metadata, timing_device, initial_counts["total"]
        ) as (segment_id, started),
        log_path.open("a", encoding="utf-8") as log_file,
    ):
        def log_event(record: dict) -> None:
            if record.get("event") == "validation":
                record = {**record, **memory_peaks(timing_device)}
            record = {
                **record,
                "segment_id": segment_id,
                "elapsed_seconds": perf_counter() - started,
            }
            if (
                record["event"] == "train"
                and record["completed_optimizer_steps"] in logged_train_steps
            ):
                record = {**record, "event": "train_replay"}
            log_file.write(json.dumps(record, allow_nan=False) + "\n")
            log_file.flush()

        # Compile inside the timed segment; monitoring and saves keep the raw model.
        training_model = (
            compile_training_model(model, COMPILE_MODE)
            if timing_device.type == "cuda" else model
        )
        updates = iter_training_updates(
            training_model,
            optimizer,
            loaders,
            **loop_config,
            initial_counts=initial_counts,
            completed_steps=completed_steps,
            device=device,
            dtype=dtype,
            scaler=scaler,
        )
        for update in updates:
            handle_training_update(
                update,
                model=model,
                optimizer=optimizer,
                loaders=loaders,
                run_dir=run_dir,
                run_metadata=run_metadata,
                resolved_config=config,
                log_event=log_event,
                monitor=monitor,
                monitoring_inputs=monitoring_inputs,
                best_dev=best_dev,
                scaler=scaler,
                published_validation=published_validations.get(
                    update["consumed_tokens"]["total"]
                ),

            )

def prepare_training_loaders(
    config: dict,
    *,
    sequence_length: int,
    device: torch.device,
) -> dict[str, BoundedTokenLoader]:
    """Validate the required streams and open them for training."""
    corpus_dir = Path(config["corpus_dir"])
    micro_batch_size = config["micro_batch_size"]
    if type(micro_batch_size) is not int or micro_batch_size < 1:
        raise ValueError("micro_batch_size must be a positive integer")

    final_budget = config["final_budget"]
    english_targets = final_budget // 4 if config["include_english"] else 0
    quotas = {"it": final_budget - english_targets, "en": english_targets}

    paths = {}
    for language, required_targets in quotas.items():
        if required_targets:
            token_dir = corpus_dir / language / "tokens"
            paths[language] = validate_training_file(token_dir, required_targets)

    return {
        language: BoundedTokenLoader(
            path,
            micro_batch_size,
            sequence_length,
            device,
            seed=config["seed"],
        )
        for language, path in paths.items()
    }

def launch_fresh_run(
    config: dict,
    run_dir: Path,
    *,
    monitor=None,
) -> None:
    """Set up a fresh adaptation run and execute it."""
    if run_dir.exists():
        raise FileExistsError(f"Fresh run needs a new directory: {run_dir}")

    _launch_run(config, run_dir, monitor=monitor, resume=False)


def launch_resume_run(run_dir: Path, *, monitor=None) -> None:
    """Resume the same run using its archived configuration and local latest.pt."""
    config = load_training_config(run_dir / "resolved_config.json")
    _launch_run(config, run_dir, monitor=monitor, resume=True)


def _launch_run(config: dict, run_dir: Path, *, monitor, resume: bool) -> None:
    if config["device"] == "auto":
        raise ValueError("Select an explicit CPU or CUDA device for CPT")
    device = choose_device(config["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CPT requests CUDA, but CUDA is unavailable")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("CPT requires a CUDA device with BF16 support")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.manual_seed_all(config["seed"])
        required_dtype, attention, loss_backend = "bf16", "flash", "liger"
    elif device.type == "cpu":
        required_dtype, attention, loss_backend = "fp32", "sdpa", "chunked"
    else:
        raise ValueError("CPT supports explicit CPU or CUDA devices")

    runtime = {
        "dtype": required_dtype,
        "attn_backend": attention,
        "loss_backend": loss_backend,
    }
    for key, expected in runtime.items():
        default = expected if device.type == "cpu" else None
        if config.get(key, default) != expected:
            raise ValueError(f"{device.type} CPT requires {key}={expected!r}")
    dtype = choose_dtype(required_dtype, device)
    scaler = torch.amp.GradScaler(device.type, enabled=(dtype == torch.float16))
    runtime.update(
        device=str(device),
        master_dtype="fp32",
        compile=device.type == "cuda",
        compile_mode=COMPILE_MODE if device.type == "cuda" else None,
        cuda_tf32=device.type == "cuda",
    )
    corpus_dir = Path(config["corpus_dir"])
    english_data_dir = Path(config["english_data_dir"])
    italian_data_dir = corpus_dir / "it" / "tokens"
    protocol_path = Path(config["evaluation_protocol"])
    if monitor is None:
        from experiments.evaluate.monitoring import evaluate_training_losses
        from experiments.evaluate.protocol import load_protocol
        from train import load_metadata

        protocol = load_protocol(protocol_path)
        for training_key, protocol_key in (
            ("monitoring_interval", "monitor_every_tokens"),
            ("permanent_interval", "checkpoint_every_tokens"),
        ):
            if config[training_key] != protocol[protocol_key]:
                raise ValueError(f"{training_key} disagrees with protocol {protocol_key}")
        if protocol["monitor_every_tokens"] != 50_000_000:
            raise ValueError("Production monitoring must occur every 50M targets")
        if protocol["checkpoint_every_tokens"] != 150_000_000:
            raise ValueError("Production permanent checkpoints must occur every 150M targets")
        if config["recovery_interval"] != 10_000_000:
            raise ValueError("Production recovery must occur every 10M targets")
        if protocol["english_frozen_targets"] != 262_144:
            raise ValueError("Monitoring requires 262,144 frozen English targets")

        dev_targets = int(load_metadata(italian_data_dir)["files"]["val_it.bin"]) - 1
        requested_dev = protocol["it_dev_targets"]
        if dev_targets != 2_000_000 or requested_dev not in ("all", dev_targets):
            raise ValueError("Monitoring requires the full 2,000,000-target Italian dev split")
        monitor = evaluate_training_losses
    else:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    protocol_text = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n"
    archived_protocol = run_dir / "resolved_protocol.json"
    if resume and archived_protocol.read_text(encoding="utf-8") != protocol_text:
        raise ValueError("Evaluation protocol differs from the archived run protocol")

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = load_initial_model(
        Path(config["base_checkpoint"]),
        expected_sha256=config["base_checkpoint_sha256"],
    )
    loaders = prepare_training_loaders(
        config, sequence_length=model.cfg.max_seq_len, device=device
    )
    model.cfg.attn_backend = attention
    model.cfg.loss_backend = loss_backend
    model.to(device=device, dtype=torch.float32)
    optimizer = build_training_optimizer(model, config, device)

    manifests = {}
    for language in loaders:
        path = corpus_dir / language / "tokens" / "metadata.json"
        manifests[path.as_posix()] = sha256_file(path)

    config_path = run_dir / "resolved_config.json"
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        archived_protocol.write_text(protocol_text, encoding="utf-8")
    run_metadata = {
        "evaluation_protocol_sha256": sha256_file(archived_protocol),
        "experiment_id": config["experiment_id"],
        "run_id": run_dir.name,
        "seed": seed,
        "base_checkpoint_sha256": config["base_checkpoint_sha256"],
        "inherited_training_tokens": config["inherited_training_tokens"],
        "data_manifest_sha256": manifests,
        "config_sha256": sha256_file(config_path),
        "runtime": runtime,
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }

    counts = {"total": 0, "it": 0, "en": 0}
    steps = 0
    if resume:
        counts, steps, saved_events = restore_recovery_checkpoint(
            run_dir / "checkpoints" / "latest.pt",
            model=model,
            optimizer=optimizer,
            loaders=loaders,
            resolved_config=config,
            run_metadata=run_metadata,
            scaler=scaler,
        )
        if saved_events != recovery_thresholds(counts["total"], config):
            raise ValueError("Recovery checkpoint event thresholds do not match")
        if counts["total"] == config["final_budget"]:
            return

    execute_training(
        model,
        optimizer,
        loaders,
        run_dir=run_dir,
        config=config,
        run_metadata=run_metadata,
        monitor=monitor,
        monitoring_inputs={
            "english_data_dir": english_data_dir,
            "italian_data_dir": italian_data_dir,
            "protocol": protocol,
        },
        initial_counts=counts,
        completed_steps=steps,
        device=device,
        dtype=dtype,
        scaler=scaler,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="MiniPLE continued pretraining")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-config", type=Path)
    mode.add_argument("--config", type=Path, help="Start a fresh run")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Resume a trusted local run")
    parser.add_argument("--run-dir", type=Path, help="Output directory for a fresh run")
    args = parser.parse_args()

    if args.config is not None:
        if args.run_dir is None:
            parser.error("--config requires --run-dir")
        launch_fresh_run(load_training_config(args.config), args.run_dir)
    elif args.run_dir is not None:
        parser.error("--run-dir is only valid with --config")
    elif args.resume is not None:
        launch_resume_run(args.resume)
    else:
        load_training_config(args.validate_config)
        print(f"PASS: valid training configuration: {args.validate_config}")


if __name__ == "__main__":
    main()