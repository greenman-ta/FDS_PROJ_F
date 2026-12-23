"""One Track F run C job: run A's or B's configuration with a frozen base and LoRA adapters.

Evaluation, Italian test and MultiBLiMP reuse the existing jobs unchanged, because run C
publishes merged checkpoints in the original format. See docs/TRACK_F_RUN_C_LORA.md.
"""

import argparse
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from experiments.track_f import jobs
from experiments.track_f.ledger import atomic_json, read_json

REPO = Path(__file__).resolve().parents[2]
SPEC = REPO / "experiments/track_f/run_c.json"
OUTPUT = Path("results/track_f/extra/run_c_lora")
ROLES = ("pilot_c", "run_c")
SOURCES = ("run_a", "run_b")
# Attempt directories of every run C phase (name, optionally followed by the ledger attempt id).
ATTEMPT = re.compile(r"(resolve_pilot_c|train_pilot_c|gate_c|resolve_run_c|train_run_c|eval_run_c_\d+|test_run_c"
                     r"|multiblimp_run_c_\d+|demo_c|summary_c|package_c)(_[0-9a-f]{32})?")
EVIDENCE = (".json", ".jsonl", ".csv", ".log", ".md", ".patch", ".tar")


def load_spec(path=SPEC):
    from experiments.training.lora import validate_lora_settings
    spec = read_json(path)
    if spec.get("label") != "exploratory_declared_before_run":
        raise ValueError("Run C must stay a declared exploratory analysis")
    if set(spec.get("sources", {})) != set(SOURCES):
        raise ValueError("Run C declares exactly the run_a and run_b source configurations")
    for source, details in spec["sources"].items():
        if set(details.get("experiment_ids", {})) != set(ROLES) or type(details.get("include_english")) is not bool:
            raise ValueError(f"Run C source {source} needs pilot_c/run_c IDs and its English-replay flag")
    validate_lora_settings(spec["lora"])
    if type(spec.get("pilot_targets")) is not int or not 20_000_000 <= spec["pilot_targets"] <= 150_000_000:
        raise ValueError("The run C pilot must stay within 20M-150M targets")
    return spec


def c_plan(plan, spec, source):
    """The frozen full plan plus the chosen source run, the run C identities and declaration."""
    if source not in SOURCES:
        raise ValueError(f"Run C source must be one of {SOURCES}, not {source!r}")
    return {**plan, "experiment_ids": {**plan["experiment_ids"], **spec["sources"][source]["experiment_ids"]},
            "run_c": {**spec, "source_run": source}}


def resolve(repo, work, plan, role):
    """Copy the source run's archived configuration; change only the identity, the adapters and the pilot budget."""
    from experiments.training.lora import validate_lora_settings
    from experiments.training.run import load_training_config
    spec = plan["run_c"]
    source = read_json(work / "training" / spec["source_run"] / "resolved_config.json")
    if source.get("include_english") is not spec["sources"][spec["source_run"]]["include_english"]:
        raise ValueError(f"The archived {spec['source_run']} configuration does not match its declared mixture")
    config = {**source, "optimizer": dict(source["optimizer"]), "experiment_id": plan["experiment_ids"][role],
              "lora": dict(spec["lora"])}
    if role == "pilot_c":
        budget = spec["pilot_targets"]
        # Same scaling as the original pilot (experiments.track_f.jobs.resolve_config).
        config.update(final_budget=budget,
                      warmup_targets=round(source["warmup_targets"] * budget / source["final_budget"]),
                      cooldown_targets=round(source["cooldown_targets"] * budget / source["final_budget"]))
    destination = work / "configs" / f"{role}.json"
    if destination.exists() and read_json(destination) != config and (work / "training" / role).exists():
        raise ValueError(f"Cannot change a started run's configuration: {role}")
    atomic_json(destination, config)
    validate_lora_settings(load_training_config(destination)["lora"])
    return {"config": str(destination)}


def train(work, role, *, probe_resume=False):
    """Same launch and recovery policy as jobs.run_training, through the LoRA entry point."""
    from experiments.evaluate.analysis.training_evidence import jsonl, training_evidence
    run = work / "training" / role
    latest = run / "checkpoints/latest.pt"
    entry = [sys.executable, "-m", "experiments.training.run_lora"]
    fresh = not run.exists()
    if fresh:
        args = entry + ["--config", str(work / "configs" / f"{role}.json"), "--run-dir", str(run)]
    else:
        if not latest.is_file():
            raise RuntimeError(f"Existing training directory has no recovery checkpoint: {run}")
        args = entry + ["--resume", str(run)]
    marker = work / f"{role}_resume_verified.json"
    if probe_resume and not marker.exists() and fresh:
        process = subprocess.Popen(args)
        interrupted = False
        try:
            while process.poll() is None:
                events = [r for r in jsonl(run / "training.jsonl") if r.get("event") == "train"]
                # Interrupt after an update that follows the first recovery checkpoint.
                if latest.exists() and events and 10_000_000 < events[-1]["consumed_tokens"]["total"] < 20_000_000:
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=60)
                    interrupted = True
                    break
                time.sleep(.2)
        finally:
            if process.poll() is None:
                process.terminate(); process.wait(timeout=60)
        if not interrupted:
            raise RuntimeError("Pilot did not exercise the requested recovery window; inspect logs")
        jobs.command(entry + ["--resume", str(run)])
    else:
        jobs.command(args)
    measured = training_evidence(run)
    if probe_resume:
        if measured["segments"] < 2 or measured["replayed_targets"] <= 0:
            raise RuntimeError("Pilot finished without a demonstrated replay; inspect recovery evidence")
        atomic_json(marker, {"replayed_targets": measured["replayed_targets"], "segments": measured["segments"]})
    return {"run_dir": str(run), **{key: measured[key] for key in ("consumed_targets", "replayed_targets", "segments")}}


def merge_check(work, role, gate, device):
    """Loss of base+adapters versus the published merged checkpoint on fixed Italian dev tokens."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from model import MiniPLE, MiniPLEConfig
    from validation_reference import sha256_file
    from experiments.training.lora import inject_lora
    run = work / "training" / role
    merged_path = jobs.selected_checkpoint(work, role)
    adapters = torch.load(run / "checkpoints/adapters" / merged_path.name, map_location="cpu", weights_only=False)
    config = read_json(run / "resolved_config.json")
    if adapters["merged_checkpoint_sha256"] != sha256_file(merged_path):
        raise ValueError("Adapter file does not belong to the published merged checkpoint")
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        length, count = gate["merge_check_length"], gate["merge_check_sequences"]
        tokens = np.memmap(Path(config["corpus_dir"]) / "it/tokens/val_it.bin", dtype=np.uint16, mode="r")
        batch = torch.from_numpy(np.asarray(tokens[:count * (length + 1)], dtype=np.int64)).view(count, length + 1).to(device)
        losses = {}
        for name in ("adapted", "merged"):
            if name == "adapted":
                state = torch.load(config["base_checkpoint"], map_location="cpu", weights_only=False)
            else:
                state = torch.load(merged_path, map_location="cpu", weights_only=False)
            cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
            cfg.attn_backend, cfg.loss_backend = "sdpa", "chunked"
            model = MiniPLE(cfg)
            model.load_state_dict(state["model"], strict=True)
            if name == "adapted":
                inject_lora(model, rank=config["lora"]["rank"], alpha=config["lora"]["alpha"])
                missing, unexpected = model.load_state_dict(adapters["adapters"], strict=False)
                if unexpected or any(key.endswith((".lora_A", ".lora_B")) for key in missing):
                    raise ValueError("Adapter tensors do not match the declared targets")
            model.to(device=device, dtype=torch.float32).eval()
            with torch.no_grad():
                logits = model(batch[:, :-1], return_logits=True)["logits"]
                losses[name] = float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1)))
            del model, state
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    difference = abs(losses["adapted"] - losses["merged"])
    return {"device": str(device), "sequences": count, "length": length, **losses, "abs_difference": difference,
            "tolerance": gate["merge_max_abs_loss_difference"], "passed": difference <= gate["merge_max_abs_loss_difference"]}


def baseline_it_dev_loss(work):
    state = read_json(work / "state.json")
    result = read_json(state["phases"]["eval_baseline"]["result_path"])
    return read_json(Path(result["evaluation_dir"]) / "evaluation.json")["loss"]["it"]["loss"]


def run_gate(work, plan, *, device=None):
    """Declared before running: resume, finite losses, Italian learning and exact merging."""
    import torch
    from experiments.evaluate.analysis.training_evidence import jsonl, training_evidence
    gate = plan["run_c"]["gate"]
    run = work / "training" / "pilot_c"
    measured = training_evidence(run)
    events = jsonl(run / "training.jsonl")
    losses = [r["loss"] for r in events if r.get("event") in ("train", "train_replay")]
    validations = [r for r in events if r.get("event") == "validation"]
    baseline = baseline_it_dev_loss(work)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks = {
        "resume_demonstrated": measured["segments"] >= gate["min_segments"] and measured["replayed_targets"] > 0,
        "finite_losses": bool(losses) and all(math.isfinite(v) for v in losses)
                         and all(math.isfinite(v[lang]["loss"]) for v in validations for lang in ("it", "en")),
        "italian_dev_below_original": bool(validations) and validations[-1]["it"]["loss"] < baseline,
    }
    merge = merge_check(work, "pilot_c", gate, device)
    checks["merged_equals_adapted"] = merge["passed"]
    loop = measured["recorded_loop_seconds"]
    result = {"checks": checks, "baseline_it_dev_loss": baseline,
              "pilot_it_dev_loss": validations[-1]["it"]["loss"] if validations else None,
              "pilot_en_loss": validations[-1]["en"]["loss"] if validations else None,
              "merge_check": merge, "consumed_targets": measured["consumed_targets"],
              "replayed_targets": measured["replayed_targets"], "segments": measured["segments"],
              "recorded_loop_seconds": loop,
              "targets_per_second": (measured["consumed_targets"] + measured["replayed_targets"]) / loop if loop else None,
              "peak_allocated_gib": measured["peak_allocated_gib"], "peak_reserved_gib": measured["peak_reserved_gib"]}
    atomic_json(work / "run_c_gate.json", result)
    if not all(checks.values()):
        raise RuntimeError(f"Run C gate failed: {checks}; see {work / 'run_c_gate.json'}")
    return result


def demo(work, plan, attempt):
    """Same fixed prompts and greedy decoding as the main demo, for run C only."""
    from validation_reference import sha256_file
    checkpoint = jobs.selected_checkpoint(work, "run_c")
    digest = sha256_file(checkpoint)
    generations = []
    for index, prompt in enumerate(plan["demo_prompts"]):
        raw = jobs.command([sys.executable, "scripts/generate.py", "--checkpoint", str(checkpoint),
                            "--data-dir", "baselines/validation", "--prompt", prompt,
                            "--temperature", "0", "--top-k", "0", "--top-p", "1", "--seed", "1337",
                            "--max-new-tokens", "96", "--no-compile", "--no-cuda-graph"], capture=True)
        (attempt / f"run_c_{index}.json").write_text(raw)
        generations.append({**json.loads(raw), "run_role": "run_c", "checkpoint_sha256": digest,
                            "checkpoint": str(checkpoint), "seed": 1337, "decoding": "greedy"})
    destination = attempt / "generations.json"
    atomic_json(destination, generations)
    return {"generations_path": str(destination)}


def completed(work):
    state = read_json(work / "state.json")
    return {name: read_json(entry["result_path"]) for name, entry in state["phases"].items()
            if entry.get("status") == "completed"}


def plot_lines(series, path, *, title, ylabel, baseline=None, chance=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, points in series.items():
        if points:
            points = sorted(points)
            ax.plot([p[0] / 1e6 for p in points], [p[1] for p in points], marker="o", markersize=3, label=label)
    if baseline is not None:
        ax.axhline(baseline, color="black", linewidth=1, label="original model")
    if chance is not None:
        ax.axhline(chance, color="grey", linestyle="--", linewidth=1, label=f"chance ({chance:g})")
    ax.set(title=title, xlabel="CPT targets (M)", ylabel=ylabel)
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)
    return path


LABELS = {"run_a": "A: IT 100%, full", "run_b": "B: IT 75% / EN 25%, full"}


def labels(source):
    mixture = "IT 75% / EN 25%" if source == "run_b" else "IT 100%"
    return {**LABELS, "run_c": f"C: {mixture}, LoRA r64 ({source[-1].upper()}'s config)"}


def summarize(repo, work, plan, attempt):
    """A/B/C tables and curves with the existing collectors; the packaged A/B bundle is untouched."""
    import csv
    import torch
    from model import MiniPLE, MiniPLEConfig
    from experiments.evaluate.analysis.build_loss_summary import build_loss_summary
    from experiments.evaluate.analysis.collect_benchmarks import collect_benchmarks
    from experiments.evaluate.analysis.collect_training_curves import collect_training_curves
    from experiments.evaluate.analysis.faq_summary import summarize_faq
    from experiments.evaluate.analysis.plot_benchmarks import plot_benchmarks
    from experiments.evaluate.analysis.training_evidence import export_training_objectives
    from experiments.track_f.posthoc_multiblimp_job import PHASE_PREFIX, load_config, plot_curves
    from experiments.training.lora import inject_lora, parameter_inventory
    spec, phases = plan["run_c"], completed(work)
    source, LABELS = spec["source_run"], labels(spec["source_run"])
    roles = ("run_a", "run_b", "run_c")
    milestones = plan["benchmark_milestones"]
    budget = milestones[-1]
    training_dirs = {role: work / "training" / role for role in roles}
    output = repo / OUTPUT
    if output.exists():
        shutil.rmtree(output)
    tables, plots = output / "tables", output / "plots"
    tables.mkdir(parents=True); plots.mkdir()

    # Held-out losses at every evaluated checkpoint, validated against the original model.
    sources = {"baseline": Path(phases["eval_baseline"]["evaluation_dir"])}
    for role in roles:
        for milestone in milestones:
            sources[f"{role}@{milestone}"] = Path(phases[f"eval_{role}_{milestone}"]["evaluation_dir"])
    losses = build_loss_summary(sources, tables / "loss_by_checkpoint.json", training_dirs=list(training_dirs.values()))
    base = losses["baseline"]
    tradeoff = [{"run": role, "cpt_targets": milestone, "it_dev_ce": losses[f"{role}@{milestone}"]["it"]["loss"],
                 "en_ce": losses[f"{role}@{milestone}"]["en"]["loss"],
                 "it_gain": base["it"]["loss"] - losses[f"{role}@{milestone}"]["it"]["loss"],
                 "en_forgetting": losses[f"{role}@{milestone}"]["en"]["loss"] - base["en"]["loss"]}
                for role in roles for milestone in milestones]
    with (tables / "it_gain_vs_en_forgetting.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(tradeoff[0])); writer.writeheader(); writer.writerows(tradeoff)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for role in roles:
        rows = [r for r in tradeoff if r["run"] == role]
        ax.plot([r["en_forgetting"] for r in rows], [r["it_gain"] for r in rows], marker="o", label=LABELS[role])
        ax.annotate("1.5B", (rows[-1]["en_forgetting"], rows[-1]["it_gain"]), fontsize=8)
    ax.set(title="Italian gain vs English forgetting (dev CE, every milestone)",
           xlabel="EN CE increase vs original (nats)", ylabel="IT dev CE decrease vs original (nats)")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(plots / "it_gain_vs_en_forgetting.png", dpi=160); plt.close(fig)

    # Monitoring curves: the existing collector validates A/B, and C through its source run's role.
    # The validated per-call CSVs stay in this attempt; the results keep one relabelled table.
    curve_rows = collect_training_curves(tables / "loss_by_checkpoint.json",
                                         {"run_a": training_dirs["run_a"], "run_b": training_dirs["run_b"]},
                                         attempt / "training_curves_ab.csv")
    curve_rows += [{**row, "run_role": "run_c"} for row in
                   collect_training_curves(tables / "loss_by_checkpoint.json", {source: training_dirs["run_c"]},
                                           attempt / "training_curves_c.csv") if row["run_role"] != "baseline"]
    with (tables / "training_curves.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(curve_rows[0])); writer.writeheader(); writer.writerows(curve_rows)
    for language, title in (("it", "Italian dev CE"), ("en", "English frozen CE")):
        series = {LABELS[role]: [(int(r["cpt_tokens_total"]), float(r["loss"])) for r in curve_rows
                                 if r["run_role"] == role and r["language"] == language] for role in roles}
        plot_lines(series, plots / f"curve_{language}_ce.png", title=f"{title} during CPT", ylabel="CE (nats)",
                   baseline=base[language]["loss"])
    evidence = export_training_objectives(training_dirs, tables)

    # Benchmarks (8 tasks + six FAQ prompts) at every milestone, with the existing collector and plots.
    evaluations = [sources["baseline"] / "evaluation.json"] + [
        Path(phases[f"eval_{role}_{m}"]["evaluation_dir"]) / "evaluation.json" for role in roles for m in milestones]
    bench_rows = collect_benchmarks(evaluations, tables / "benchmark_metrics.csv",
                                    training_dirs=list(training_dirs.values()),
                                    baseline_evaluation=sources["baseline"] / "evaluation.json")
    plot_benchmarks(tables / "benchmark_metrics.csv", plots / "benchmarks")
    summarize_faq(bench_rows, tables / "faq_by_checkpoint.csv")

    # MultiBLiMP-ita (post hoc, exploratory): A/B from the post-hoc phases, C from this workflow.
    multiblimp = {"baseline": phases[PHASE_PREFIX + "baseline"]}
    for role in ("run_a", "run_b"):
        multiblimp.update({f"{role}@{m}": phases[f"{PHASE_PREFIX}{role}_{m}"] for m in milestones})
    multiblimp.update({f"run_c@{m}": phases[f"multiblimp_run_c_{m}"] for m in milestones})
    blimp_rows = collect_benchmarks([r["evaluation_path"] for r in multiblimp.values()], tables / "multiblimp_ita.csv",
                                    training_dirs=list(training_dirs.values()),
                                    baseline_evaluation=multiblimp["baseline"]["evaluation_path"])
    ids = plan["experiment_ids"]
    plot_curves(blimp_rows, plots, chance=load_config()["chance"], labels={ids[role]: LABELS[role] for role in roles})
    for metric in ("acc", "acc_norm"):
        (plots / f"curve_{metric}.png").rename(plots / f"multiblimp_{metric}.png")

    # Reserved Italian test and final-checkpoint table.
    test = {role: read_json(Path(phases[f"test_{role}"]["evaluation_dir"]) / "italian_test_loss.json")
            for role in ("baseline",) + roles}
    final = {"baseline": base, **{role: losses[f"{role}@{budget}"] for role in roles}}
    blimp_final = {"baseline": multiblimp["baseline"]["acc"], **{role: multiblimp[f"{role}@{budget}"]["acc"] for role in roles}}
    for role in final:
        if test[role]["checkpoint_sha256"] != final[role]["checkpoint_sha256"]:
            raise ValueError("Reserved test belongs to a different checkpoint")

    # Parameter inventory of run C (protocol: trainable, total during training, deployed).
    trained = read_json(training_dirs["run_c"] / "resolved_config.json")["lora"]
    state = torch.load(jobs.selected_checkpoint(work, "run_c"), map_location="cpu", weights_only=False, mmap=True)
    with torch.device("meta"):
        model = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"]))
        inject_lora(model, rank=trained["rank"], alpha=trained["alpha"])
    inventory = {**parameter_inventory(model), "lora": trained, "reference_total": 146_496_016}
    inventory["within_band"] = abs(inventory["total_during_training"] - 146_496_016) <= 0.1 * 146_496_016
    del state, model

    with (work / "ledger.csv").open(newline="", encoding="utf-8") as file:
        ledger = list(csv.DictReader(file))
    hours = {mode: sum(float(r["allocated_gpu_hours"]) for r in ledger if r["mode"] == mode and r["allocated_gpu_hours"])
             for mode in ("run_c_lora", "posthoc_multiblimp")}
    gate = phases["gate_c"]
    loop = {role: evidence[role]["recorded_loop_seconds"] for role in roles}
    throughput = {role: (evidence[role]["consumed_targets"] + evidence[role]["replayed_targets"]) / loop[role]
                  if loop[role] else None for role in roles}
    summary = {"analysis": spec["label"], "declaration": spec["declaration"], "source_run": source, "experiment_ids": ids,
               "final": {role: {"it_dev_ce": final[role]["it"]["loss"], "en_ce": final[role]["en"]["loss"],
                                "it_test_ce": test[role]["loss"], "multiblimp_acc": blimp_final[role]}
                         for role in final},
               "parameters_run_c": inventory, "gate": gate, "allocated_gpu_hours": hours,
               "training": {role: {key: evidence[role][key] for key in
                                   ("consumed_targets", "replayed_targets", "segments", "recorded_loop_seconds",
                                    "peak_allocated_gib", "peak_reserved_gib")} | {"targets_per_second": throughput[role]}
                            for role in roles}}
    atomic_json(output / "summary.json", summary)

    letter = source[-1].upper()
    lines = [f"# Track F run C: LoRA on run {letter}'s configuration (exploratory)", "",
             f"Declared before running in [{Path(spec['declaration']).name}]({Path(spec['declaration']).name}). "
             f"Source chosen at launch: `--source {source}`. "
             f"Run C equals run {letter} except that every base parameter is frozen and only LoRA adapters train. "
             "Single seed, single learning rate per method: descriptive evidence, not a pre-registered result.", "",
             "## Final checkpoints (1.5B CPT targets)", "",
             "| Model | IT dev CE | EN CE | IT test CE | MultiBLiMP-ita acc |", "|---|---:|---:|---:|---:|"]
    for role, label in (("baseline", "Original 50B model"),) + tuple((r, LABELS[r]) for r in roles):
        row = summary["final"][role]
        lines.append(f"| {label} | {row['it_dev_ce']:.4f} | {row['en_ce']:.4f} | {row['it_test_ce']:.4f} | {row['multiblimp_acc']:.4f} |")
    lines += ["", "## Parameters of run C", "",
              f"Trainable (adapters): {inventory['trainable']:,}. Total during training: {inventory['total_during_training']:,} "
              f"(within ±10% of 146,496,016: {'yes' if inventory['within_band'] else 'NO'}). "
              f"Deployed after merging: {inventory['deployed_merged']:,}. Adapter files: `runs/track_f/training/run_c/checkpoints/adapters/`.", "",
              "## Cost and throughput", "",
              f"Allocated GPU-hours, run C workflow: {hours['run_c_lora']:.3f}; MultiBLiMP post hoc: {hours['posthoc_multiblimp']:.3f}.", "",
              "| Run | CPT + replayed targets / loop second | Peak allocated GiB |", "|---|---:|---:|"]
    for role in roles:
        rate = f"{throughput[role]:,.0f}" if throughput[role] else "not recorded"
        lines.append(f"| {LABELS[role]} | {rate} | {evidence[role]['peak_allocated_gib']} |")
    lines += ["", "## Pilot gate", "", "```json", json.dumps(gate["checks"], indent=2), "```", "",
              "## Figures", ""]
    for path in sorted(plots.glob("*.png")):
        lines.append(f"![{path.stem}](plots/{path.name})")
    lines += ["", "Benchmark bar charts: `plots/benchmarks/`. Tables: `tables/`.", "",
              "## Limits", "",
              "- Added after run A's results; exploratory and single seed.",
              "- One learning rate per method (Muon 8e-4 for full CPT and for adapters). The same number is not the same "
              "effective step on the weights; Liu, Wang and Zhang 2026 (arXiv:2605.06654) show single-learning-rate "
              "comparisons of LoRA and full fine-tuning can reverse. Read the full curves, not one point.",
              "- MultiBLiMP-ita is post hoc for every run (docs/TRACK_F_POSTHOC_MULTIBLIMP.md).", ""]
    (output / "TECHNICAL_REPORT.md").write_text("\n".join(lines))
    demo_dir = output / "demo"; demo_dir.mkdir()
    shutil.copyfile(phases["demo_c"]["generations_path"], demo_dir / "generations_run_c.json")
    shutil.copyfile(repo / spec["declaration"], output / Path(spec["declaration"]).name)
    shutil.copyfile(SPEC, output / SPEC.name)
    return {"results_dir": str(output), "summary": str(output / "summary.json")}


def package(repo, work, attempt):
    """Merged final checkpoint, its adapters, configs, raw attempt evidence and the results folder."""
    from validation_reference import sha256_file
    destination = work / "package"; destination.mkdir(exist_ok=True)
    path = destination / "track_f_run_c.tar"
    final = jobs.selected_checkpoint(work, "run_c")
    temporary = path.with_suffix(".tar.tmp")
    with tarfile.open(temporary, "w") as archive:
        archive.add(repo / OUTPUT, arcname=OUTPUT.as_posix())
        for role in ROLES:
            archive.add(work / "configs" / f"{role}.json", arcname=f"runs/track_f/configs/{role}.json")
            for candidate in sorted((work / "training" / role).rglob("*")):
                if candidate.is_file() and candidate.suffix in (".json", ".jsonl", ".csv", ".log", ".md"):
                    archive.add(candidate, arcname="runs/track_f/" + candidate.relative_to(work).as_posix())
        for item in (final, final.parent / "adapters" / final.name):
            archive.add(item, arcname="runs/track_f/" + item.relative_to(work).as_posix())
        for name in ("run_c_gate.json",):
            archive.add(work / name, arcname=f"runs/track_f/{name}")
        # Raw evidence of every run C attempt (evaluations, reserved test, MultiBLiMP, logs), as in the main package.
        # The current package attempt is appended by artifacts.finalize_package.
        for directory in sorted((work / "attempts").iterdir()):
            if directory.is_dir() and directory != attempt and ATTEMPT.fullmatch(directory.name):
                for candidate in sorted(directory.rglob("*")):
                    if candidate.is_file() and candidate.suffix in EVIDENCE:
                        archive.add(candidate, arcname="runs/track_f/" + candidate.relative_to(work).as_posix())
    temporary.replace(path)
    # Same payload boundary as the main package, so artifacts.finalize_package can append the final ledger.
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        last = members[-1]
        data_end = last.offset_data + ((last.size + 511) // 512) * 512
    return {"package": str(path), "payload_data_end": data_end, "final_checkpoint_sha256": sha256_file(final)}


def execute(spec):
    repo, work, attempt = (Path(spec[key]) for key in ("repo", "work", "attempt"))
    plan, action = spec["plan"], spec["action"]
    import os
    os.chdir(repo)
    if action == "resolve":
        return resolve(repo, work, plan, spec["role"])
    if action == "train":
        return train(work, spec["role"], probe_resume=spec.get("probe_resume", False))
    if action == "gate":
        return run_gate(work, plan)
    if action in ("evaluate", "test"):
        return jobs.execute(spec)
    if action == "multiblimp":
        from experiments.track_f.posthoc_multiblimp_job import evaluate_checkpoint
        return evaluate_checkpoint(spec)
    if action == "demo":
        return demo(work, plan, attempt)
    if action == "summary":
        return summarize(repo, work, plan, attempt)
    if action == "package":
        return package(repo, work, attempt)
    raise ValueError(f"Unknown run C job: {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    atomic_json(Path(spec["attempt"]) / "result.json", execute(spec))


if __name__ == "__main__":
    main()
