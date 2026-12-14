"""Sequential, restartable Track F workflow for one allocated Vast GPU."""

import argparse
import fcntl
import json
import re
import signal
import sys
from pathlib import Path

from experiments.track_f.ledger import Workflow, atomic_json, read_json

REPO = Path(__file__).resolve().parents[1]


def validate_plan(plan, mode):
    if plan.get("seed") != 1337 or plan.get("native_task") != "evalita_faq":
        raise ValueError("Plan must preserve seed 1337 and the approved six-prompt Evalita FAQ task")
    if mode in ("pilot", "full"):
        for field in ("warmup_targets", "cooldown_targets", "pilot_targets"):
            if type(plan.get(field)) is not int or plan[field] < 0:
                raise ValueError(f"Decision required before {mode}: {field}")
        if plan["warmup_targets"] + plan["cooldown_targets"] > 1_500_000_000:
            raise ValueError("Warmup/cooldown exceed scientific budget")
        if plan.get("training_objective") != "full_vocabulary":
            raise ValueError("Decision required: current trainer supports only full_vocabulary")
        if not 20_000_000 <= plan["pilot_targets"] <= 150_000_000:
            raise ValueError("Pilot must exercise recovery within a bounded 20M–150M budget")
    if mode == "full":
        milestones = plan.get("benchmark_milestones")
        allowed = set(range(150_000_000, 1_500_000_001, 150_000_000))
        if not isinstance(milestones, list) or not milestones or any(type(v) is not int or v not in allowed for v in milestones):
            raise ValueError("Choose a common benchmark milestone subset after the pilot")
        if milestones != sorted(set(milestones)) or milestones[-1] != 1_500_000_000:
            raise ValueError("Milestones must be unique, sorted and include the final checkpoint")
        if plan.get("pilot_approved") is not True:
            raise ValueError("Review pilot evidence and set pilot_approved before full")
    ids = plan.get("experiment_ids", {})
    if set(ids) != {"baseline", "run_a", "run_b", "pilot"} or any(
        not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value)
        for value in ids.values()
    ):
        raise ValueError("Provide four safe, explicit experiment IDs")
    if len(set(ids.values())) != 4:
        raise ValueError("Original, A, B and pilot need distinct experiment IDs")
    if not isinstance(plan.get("demo_prompts"), list) or not plan["demo_prompts"] or any(not isinstance(p, str) or not p.strip() for p in plan["demo_prompts"]):
        raise ValueError("Fixed, disclosed demonstration prompts are required")


def phase_plan(mode, plan):
    """Return a deterministic phase order; no GPU or data access occurs here."""
    if mode == "prepare":
        return [("environment", "preflight", {}), ("checkpoint", "checkpoint", {}),
                ("corpus", "corpus", {}), ("tokenizer", "tokenizer", {}),
                ("eval_baseline", "evaluate", {"role": "baseline"})]
    if mode == "pilot":
        return [("resolve_pilot", "resolve", {"role": "pilot"}),
                ("train_pilot", "train", {"role": "pilot", "probe_resume": True}),
                ("eval_pilot", "evaluate", {"role": "pilot"}),
                ("pilot_summary", "pilot_summary", {})]
    if mode == "full":
        phases = []
        for role in ("run_a", "run_b"):
            phases.extend([(f"resolve_{role}", "resolve", {"role": role}), (f"train_{role}", "train", {"role": role})])
            phases.extend((f"eval_{role}_{milestone}", "evaluate", {"role": role, "milestone": milestone}) for milestone in plan["benchmark_milestones"])
        phases.extend((f"test_{role}", "test", {"role": role}) for role in ("baseline", "run_a", "run_b"))
        phases.extend([("demo", "demo", {}), ("report", "report", {}), ("package", "package", {})])
        return phases
    return [("report", "report", {})]


def execute_workflow(mode, plan, *, repo=REPO, work=None, executor=None, dry_run=False):
    validate_plan(plan, mode)
    repo = Path(repo)
    work = Path(work or repo / "runs/track_f").resolve()
    print(f"Results: {(repo / 'results/track_f').resolve()}", flush=True)
    steps = phase_plan(mode, plan)
    if dry_run:
        # Show all dependency-ordered jobs without setup, downloads or model execution.
        for name, action, settings in steps:
            print(json.dumps({"phase": name, "action": action, **settings}))
        return steps
    kwargs = {"executor": executor} if executor is not None else {}
    flow = Workflow(work, repo, mode, plan, allocated_gpu=mode != "report", **kwargs)
    if mode in ("pilot", "full") and flow.state["phases"].get("eval_baseline", {}).get("status") != "completed":
        raise ValueError("Complete prepare and the original baseline first")
    if mode == "full" and flow.state["phases"].get("pilot_summary", {}).get("status") != "completed":
        raise ValueError("Complete and review the pilot first")
    from experiments.track_f.provenance import freeze_evaluation_contract, export_proposal
    if mode != "report":
        freeze_evaluation_contract(repo, work, plan)
    export_proposal(repo, work, plan)
    # Freeze all scientific choices once the first full run starts.
    frozen = work / "full_plan.json"
    if frozen.exists() and read_json(frozen) != plan:
        raise ValueError("The scientific run plan is frozen; record a separate experiment for changes")
    if mode == "full" and not frozen.exists():
        atomic_json(frozen, plan)
    for name, action, settings in steps:
        if mode == "report":
            flow.state["phases"].pop(name, None)
        def make_command(attempt, action=action, settings=settings):
            spec = {"repo": str(repo), "work": str(work), "attempt": str(attempt),
                    "plan": plan, "action": action, **settings}
            atomic_json(attempt / "spec.json", spec)
            if action == "preflight":
                return ["bash", str(repo / "experiments/track_f/bootstrap.sh"), str(attempt / "spec.json")]
            python = repo / ".venv/bin/python"
            return [str(python) if python.exists() else sys.executable, "-m", "experiments.track_f.jobs", "--spec", str(attempt / "spec.json")]
        training_dir = work / "training" / settings["role"] if action == "train" else None
        try:
            result = flow.phase(name, make_command, training_dir=training_dir,
                       experiment_id=plan["experiment_ids"].get(settings.get("role"), ""),
                       attempts=4 if training_dir is not None else 1)
        finally:
            export_proposal(repo, work, plan)
        if action in ("report", "package"):
            from experiments.track_f.artifacts import finalize_results, finalize_package
            finalize_results(repo, work)
            if action == "package" and "sha256" not in result:
                result_path = Path(flow.state["phases"][name]["result_path"])
                result = finalize_package(result, repo, work, result_path.parent)
                atomic_json(result_path, result)
                print(f"Download: scp -P SSH_PORT USER@HOST:{result['package']} ./")
    print(f"Results: {(repo / 'results/track_f').resolve()}", flush=True)
    if mode == "pilot":
        print(f"Pilot complete; review {work / 'pilot_summary.json'} before approving full")
    return flow.state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot", "full", "report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = read_json(args.plan)
    work = (args.work_dir or REPO / "runs/track_f").resolve()
    if args.dry_run:
        execute_workflow(args.mode, plan, work=work, dry_run=True)
        return
    work.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS even when the process is killed.
    with (work / ".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another Track F workflow is active in this workspace")
        previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            execute_workflow(args.mode, plan, work=work)
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
