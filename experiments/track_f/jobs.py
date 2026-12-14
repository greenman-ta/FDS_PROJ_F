"""Small subprocess jobs reusing the existing preparation, training and scoring code."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from experiments.track_f.ledger import atomic_json, read_json

BASE_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"


def command(args, *, capture=False):
    if capture:
        return subprocess.check_output(args, text=True)
    subprocess.run(args, check=True)


def selected_checkpoint(work, role, milestone=None):
    if role == "baseline":
        return Path("baselines/50b/final_l3_mix.pt").resolve()
    run = Path(work) / "training" / role
    registry = read_json(run / "checkpoints.json")
    entries = [e for e in registry["checkpoints"] if e["is_final"]] if milestone is None else [e for e in registry["checkpoints"] if e["requested_milestone_tokens"] == milestone]
    if len(entries) != 1:
        raise ValueError(f"Expected exactly one checkpoint for {role}/{milestone}")
    from validation_reference import sha256_file
    path = run / entries[0]["path"]
    if sha256_file(path) != entries[0]["sha256"]:
        raise ValueError("Registry checkpoint hash mismatch")
    return path


def resolve_config(repo, work, plan, role):
    """Resolve existing templates, then invoke the trainer's own validator."""
    from validation_reference import sha256_file
    from experiments.training.run import load_training_config
    template = "cpt_it75_en25.template.json" if role == "run_b" else "cpt_it100.template.json"
    config = read_json(repo / "experiments/training/configs" / template)
    checkpoint = repo / "baselines/50b/final_l3_mix.pt"
    if sha256_file(checkpoint) != BASE_SHA256:
        raise ValueError("Original checkpoint hash mismatch")
    budget = plan["pilot_targets"] if role == "pilot" else 1_500_000_000
    warmup, cooldown = plan["warmup_targets"], plan["cooldown_targets"]
    if role == "pilot":
        warmup = round(warmup * budget / 1_500_000_000)
        cooldown = round(cooldown * budget / 1_500_000_000)
    config.update(experiment_id=plan["experiment_ids"][role], base_checkpoint=str(checkpoint),
                  base_checkpoint_sha256=BASE_SHA256, inherited_training_tokens=49_999_872_000,
                  corpus_dir=str(work / "corpus"), english_data_dir=str(repo / "baselines/validation"),
                  evaluation_protocol=str(repo / "experiments/evaluate/configs/evaluation_protocol.json"),
                  training_objective=plan["training_objective"], final_budget=budget,
                  micro_batch_size=20, max_update_targets=163_840, grad_clip=1.0,
                  warmup_targets=warmup, cooldown_targets=cooldown)
    config["optimizer"].update(weight_decay=.1, beta1=.9, beta2=.95, muon_momentum=.95, muon_ns_steps=5)
    destination = work / "configs" / f"{role}.json"
    if destination.exists() and read_json(destination) != config:
        run = work / "training" / role
        if run.exists():
            raise ValueError(f"Cannot change a started run's configuration: {role}")
    atomic_json(destination, config)
    load_training_config(destination)
    return {"config": str(destination)}


def run_training(work, role, *, probe_resume=False):
    """Use the trainer CLI; never restart an existing directory from scratch."""
    from experiments.evaluate.analysis.training_evidence import jsonl, training_evidence
    run = work / "training" / role
    latest = run / "checkpoints/latest.pt"
    fresh = not run.exists()
    if fresh:
        args = [sys.executable, "-m", "experiments.training.run", "--config", str(work / "configs" / f"{role}.json"), "--run-dir", str(run)]
    else:
        if not latest.is_file():
            raise RuntimeError(f"Existing training directory has no recovery checkpoint: {run}")
        args = [sys.executable, "-m", "experiments.training.run", "--resume", str(run)]
    marker = work / "pilot_resume_verified.json"
    if probe_resume and not marker.exists() and fresh:
        process = subprocess.Popen(args)
        interrupted = False
        try:
            while process.poll() is None:
                events = [r for r in jsonl(run / "training.jsonl") if r.get("event") == "train"]
                # Wait until an update *after* the first recovery has been logged.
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
        command([sys.executable, "-m", "experiments.training.run", "--resume", str(run)])
    else:
        command(args)
    measured = training_evidence(run)
    if probe_resume:
        if measured["segments"] < 2 or measured["replayed_targets"] <= 0:
            raise RuntimeError("Pilot finished without a demonstrated replay; inspect recovery evidence")
        atomic_json(marker, {"replayed_targets": measured["replayed_targets"], "segments": measured["segments"]})
    return {"run_dir": str(run), **{key: measured[key] for key in ("consumed_targets", "replayed_targets", "segments")}}


def execute(spec):
    repo, work, attempt = (Path(spec[key]) for key in ("repo", "work", "attempt"))
    plan, action = spec["plan"], spec["action"]
    os.chdir(repo)
    if action == "preflight":
        import torch
        if sys.version_info[:2] != (3, 12) or not torch.cuda.is_available():
            raise RuntimeError("Production requires Python 3.12 and visible CUDA")
        available = shutil.disk_usage(work).free
        if available < plan["minimum_free_disk_gib"] * 2**30:
            raise RuntimeError("Insufficient disk space for the declared workspace budget")
        command([sys.executable, "scripts/check_starter.py"])
        command([sys.executable, "scripts/verify_artifacts.py", "--checkpoints", "none"])
        command([sys.executable, "-m", "pytest", "experiments/evaluate/tests", "experiments/tests", "-q"])
        command([sys.executable, "-m", "unittest", "discover", "-s", "experiments/training/tests", "-p", "test_*.py", "-v"])
        return {"free_disk_bytes": available, "gpu": torch.cuda.get_device_name(0)}
    if action == "checkpoint":
        command([sys.executable, "scripts/download_checkpoints.py", "--checkpoint", "50b"])
        from validation_reference import sha256_file
        checkpoint = repo / "baselines/50b/final_l3_mix.pt"
        if sha256_file(checkpoint) != BASE_SHA256:
            raise ValueError("Original checkpoint identity mismatch")
        return {"checkpoint": str(checkpoint), "sha256": BASE_SHA256}
    if action == "corpus":
        corpus = work / "corpus"
        if corpus.exists():
            raise RuntimeError("Corpus directory already exists without a completed preparation state; preserve it and inspect the failed attempt")
        command([sys.executable, "-m", "experiments.prepare_datasets", "--out-dir", str(corpus),
                 "--train-it-tokens", "1500000000", "--train-en-tokens", "375000000",
                 "--dev-it-tokens", "2000000", "--test-it-tokens", "5000000"])
        return {"corpus_dir": str(corpus)}
    if action == "tokenizer":
        output = attempt / "tokenizer"
        corpus = work / "corpus"
        command([sys.executable, "-m", "experiments.evaluate.analysis.tokenizer_stats",
                 "--it-dev", str(corpus / "it/raw/dev.jsonl.gz"),
                 "--en-reference", str(corpus / "en/reference/reference.jsonl.gz"),
                 "--it-metadata", str(corpus / "it/tokens/metadata.json"),
                 "--en-metadata", str(corpus / "en/tokens/metadata.json"), "--output", str(output)])
        return {"output_dir": str(output)}
    if action == "resolve":
        return resolve_config(repo, work, plan, spec["role"])
    if action == "train":
        return run_training(work, spec["role"], probe_resume=spec.get("probe_resume", False))
    if action == "evaluate":
        checkpoint = selected_checkpoint(work, spec["role"], spec.get("milestone"))
        output = attempt / f"evaluation_{attempt.name}"
        command([sys.executable, "-m", "experiments.run_evaluation", "--checkpoint", str(checkpoint),
                 "--experiment-id", plan["experiment_ids"][spec["role"]], "--full", "--scientific",
                 "--italian-data-dir", str(work / "corpus/it/tokens"), "--italian-target-count", "2000000",
                 "--batch-size", "8", "--loss-batch-size", "4", "--loss-device", "cuda", "--loss-dtype", "bf16",
                 "--output-dir", str(output)])
        return {"evaluation_dir": str(output), "checkpoint": str(checkpoint)}
    if action == "test":
        from experiments.evaluate.evaluation import evaluate_italian_test
        checkpoint = selected_checkpoint(work, spec["role"])
        output = attempt / f"evaluation_{attempt.name}"
        evaluate_italian_test(checkpoint, work / "corpus/it/tokens", output, 5_000_000,
                              batch_size=4, device_spec="cuda", dtype_spec="bf16")
        return {"evaluation_dir": str(output), "checkpoint": str(checkpoint)}
    if action == "demo":
        from validation_reference import sha256_file
        generations = []
        for role in ("baseline", "run_a", "run_b"):
            checkpoint = selected_checkpoint(work, role)
            digest = sha256_file(checkpoint)
            for index, prompt in enumerate(plan["demo_prompts"]):
                raw = command([sys.executable, "scripts/generate.py", "--checkpoint", str(checkpoint),
                               "--data-dir", "baselines/validation", "--prompt", prompt,
                               "--temperature", "0", "--top-k", "0", "--top-p", "1", "--seed", "1337",
                               "--max-new-tokens", "96", "--no-compile", "--no-cuda-graph"], capture=True)
                (attempt / f"{role}_{index}.json").write_text(raw)
                generated = json.loads(raw)
                generations.append({**generated, "run_role": role, "checkpoint_sha256": digest,
                                    "checkpoint": str(checkpoint), "seed": 1337, "decoding": "greedy"})
        destination = attempt / "generations.json"; atomic_json(destination, generations)
        return {"generations_path": str(destination)}
    if action == "pilot_summary":
        from experiments.evaluate.analysis.training_evidence import training_evidence, jsonl
        measured = training_evidence(work / "training/pilot")
        result = {key: value for key, value in measured.items() if key != "rows"}
        events = jsonl(work / "training/pilot/training.jsonl")
        result["monitor_seconds"] = [r["monitor_seconds"] for r in events if r.get("event") == "validation" and "monitor_seconds" in r]
        result["checkpoint_seconds"] = [{"targets": r["consumed_tokens"]["total"], "seconds": r["checkpoint_seconds"],
                                          "recovery": r["recovery"], "permanent": r["permanent"]}
                                         for r in events if r.get("event") == "checkpoint"]
        import csv
        with (work / "ledger.csv").open(newline="", encoding="utf-8") as file:
            attempts = list(csv.DictReader(file))
        result["full_evaluation_seconds"] = [float(r["wall_seconds"]) for r in attempts
                                             if r["phase"] == "eval_pilot" and r["status"] == "completed"]
        result["checkpoint_sizes"] = {p.name: p.stat().st_size for p in (work / "training/pilot/checkpoints").glob("*.pt")}
        # Segment time is an end-to-end loop measurement, including evaluation/save overhead.
        targets = sum(row["update_targets"] for row in measured["rows"])
        result["loop_targets_per_second"] = targets / measured["recorded_loop_seconds"]
        result["estimated_two_runs_loop_hours"] = 3_000_000_000 / result["loop_targets_per_second"] / 3600
        result["estimate_limit"] = "Extrapolation only; add setup, selected benchmark evaluations, final tests and demo; pilot includes recovery overhead"
        result["decision_required"] = "Approve runtime settings and a common permanent-checkpoint subset before full"
        atomic_json(work / "pilot_summary.json", result)
        return {"pilot_summary": str(work / "pilot_summary.json")}
    if action == "report":
        from experiments.evaluate.analysis.track_f_bundle import build_bundle
        output = build_bundle(repo, work, plan)
        return {"results_dir": str(output)}
    if action == "package":
        package = work / "package"; package.mkdir(exist_ok=True)
        path = package / "track_f_results.tar"
        temporary = path.with_suffix(".tar.tmp")
        finals = {selected_checkpoint(work, role) for role in ("run_a", "run_b")}
        with tarfile.open(temporary, "w") as archive:
            for candidate in sorted(work.rglob("*")):
                if (not candidate.is_file() or package in candidate.parents or attempt in candidate.parents
                        or candidate in {work / "ledger.csv", work / "state.json"}):
                    continue
                if candidate.suffix == ".pt":
                    if candidate.name != "best.pt" and candidate not in finals:
                        continue
                elif candidate.suffix not in (".json", ".jsonl", ".csv", ".log", ".md", ".patch", ".tar"):
                    continue
                archive.add(candidate, arcname="runs/track_f/" + candidate.relative_to(work).as_posix())
        temporary.replace(path)
        with tarfile.open(path) as archive:
            members = archive.getmembers()
            last = members[-1] if members else None
            data_end = last.offset_data + ((last.size + 511) // 512) * 512 if last else 0
        return {"package": str(path), "payload_data_end": data_end}
    raise ValueError(f"Unknown job: {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    result = execute(spec)
    atomic_json(Path(spec["attempt"]) / "result.json", result)


if __name__ == "__main__":
    main()
