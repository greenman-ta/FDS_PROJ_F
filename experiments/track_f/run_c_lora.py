"""Track F run C after the main workflow: MultiBLiMP on A/B first, then LoRA on A's or B's configuration.

The source run is a launch parameter: `--source run_a|run_b`, or the environment variable
TRACK_F_RUN_C_SOURCE (for example set among the Vast instance's environment variables).
A and B differ only in the batch mixture (include_english); run C copies the chosen run's
archived configuration and adds adapters. Once run C has started, the source is fixed.

Waits for the Track F workflow lock and requires the completed, packaged full workflow.
It first completes the post-hoc MultiBLiMP-ita phases (skipped if the post-hoc script
already ran them), so the order is fixed whichever waiting process gets the lock first.
Then: pilot, declared gate, training, the full evaluation suite at every milestone,
Italian test, MultiBLiMP, demo, A/B/C summary and package. Every step is a ledger attempt
and completed steps are skipped on restart. See docs/TRACK_F_RUN_C_LORA.md.
"""

import argparse
import fcntl
import os
import shutil
import signal
import sys
from pathlib import Path

from experiments.run_track_f import validate_plan
from experiments.track_f import posthoc_multiblimp as posthoc
from experiments.track_f.ledger import Workflow, atomic_json, read_json
from experiments.track_f.run_c_lora_job import OUTPUT, SOURCES, c_plan, load_spec

REPO = Path(__file__).resolve().parents[2]
MODE = "run_c_lora"
JOB = "experiments.track_f.run_c_lora_job"
ENVIRONMENT = "TRACK_F_RUN_C_SOURCE"


def phase_plan(plan):
    milestones = plan["benchmark_milestones"]
    steps = [("resolve_pilot_c", {"action": "resolve", "role": "pilot_c"}),
             ("train_pilot_c", {"action": "train", "role": "pilot_c", "probe_resume": True}),
             ("gate_c", {"action": "gate"}),
             ("resolve_run_c", {"action": "resolve", "role": "run_c"}),
             ("train_run_c", {"action": "train", "role": "run_c"})]
    steps += [(f"eval_run_c_{m}", {"action": "evaluate", "role": "run_c", "milestone": m}) for m in milestones]
    steps += [("test_run_c", {"action": "test", "role": "run_c"})]
    steps += [(f"multiblimp_run_c_{m}", {"action": "multiblimp", "role": "run_c", "milestone": m}) for m in milestones]
    steps += [("demo_c", {"action": "demo"}), ("summary_c", {"action": "summary"}), ("package_c", {"action": "package"})]
    return steps


def command_factory(repo, work, plan, job, settings):
    def make_command(attempt):
        spec = {"repo": str(repo), "work": str(work), "attempt": str(attempt), "plan": plan, **settings}
        atomic_json(attempt / "spec.json", spec)
        python = repo / ".venv/bin/python"
        return [str(python) if python.exists() else sys.executable, "-m", job, "--spec", str(attempt / "spec.json")]
    return make_command


def execute(plan, source, *, repo=REPO, work=None, executor=None, wait=True, dry_run=False, spec_path=None):
    validate_plan(plan, "full")
    spec = load_spec(spec_path) if spec_path else load_spec()
    repo = Path(repo)
    work = Path(work or repo / "runs/track_f").resolve()
    plan_c = c_plan(plan, spec, source)
    print(f"Run C source configuration: {source} ({plan_c['experiment_ids']['run_c']})", flush=True)
    before = posthoc.phase_plan(plan)
    steps = phase_plan(plan)
    if dry_run:
        for name, settings in before:
            print({"phase": name, "mode": posthoc.MODE, **settings})
        for name, settings in steps:
            print({"phase": name, "mode": MODE, **settings})
        return before + steps
    with (work / ".workflow.lock").open("a") as lock:
        print("Waiting for the Track F workflow to release its lock...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(work / "state.json")
        if state["phases"].get("package", {}).get("status") != "completed":
            raise SystemExit("The full Track F workflow did not complete; run C not started")
        frozen = work / "full_plan.json"
        if not frozen.exists() or read_json(frozen) != plan:
            raise SystemExit("Use the frozen full plan for run C")
        marker = work / "run_c_source.json"
        if marker.exists() and read_json(marker)["source_run"] != source:
            raise SystemExit(f"Run C already started from {read_json(marker)['source_run']}; "
                             "its source cannot change (record a separate experiment instead)")
        kwargs = {"executor": executor} if executor is not None else {}
        # 1. MultiBLiMP-ita on the original model, A and B (same phases as the post-hoc script).
        first = Workflow(work, repo, posthoc.MODE, plan, **kwargs)
        for name, settings in before:
            first.phase(name, command_factory(repo, work, plan, posthoc.JOB, settings),
                        experiment_id=plan["experiment_ids"].get(settings.get("role"), ""))
        posthoc.finalize((repo / posthoc.OUTPUT).resolve(), work)
        # 2. Run C.
        output = (repo / OUTPUT).resolve()
        print(f"Run C results: {output}", flush=True)
        if not marker.exists():
            atomic_json(marker, {"source_run": source, "experiment_ids": plan_c["experiment_ids"]})
        flow = Workflow(work, repo, MODE, plan_c, **kwargs)
        for name, settings in steps:
            training_dir = work / "training" / settings["role"] if settings["action"] == "train" else None
            flow.phase(name, command_factory(repo, work, plan_c, JOB, settings), training_dir=training_dir,
                       experiment_id=plan_c["experiment_ids"].get(settings.get("role"), ""),
                       attempts=4 if training_dir is not None else 1)
        finalize(repo, output, work, Path(flow.state["phases"]["package_c"]["result_path"]))
        print(f"Run C results: {output}", flush=True)
        return flow.state


def finalize(repo, output, work, result_path):
    """After every attempt closed: ledger snapshot and checksums, then the main package finalizer."""
    from experiments.evaluate.analysis.track_f_bundle import write_checksums
    from experiments.track_f.artifacts import finalize_package
    shutil.copyfile(work / "ledger.csv", output / "ledger.csv")
    write_checksums(output)
    result = read_json(result_path)
    if "sha256" not in result:
        result = finalize_package(result, repo, work, result_path.parent)
        atomic_json(result_path, result)
    print(f"Download: scp -P SSH_PORT USER@HOST:{result['package']} ./", flush=True)


def parse_args(argv=None, environ=os.environ):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", choices=SOURCES, default=environ.get(ENVIRONMENT),
                        help=f"Run whose configuration C copies (default: ${ENVIRONMENT})")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wait", action="store_true", help="Fail instead of waiting if the workflow is active")
    args = parser.parse_args(argv)
    if args.source not in SOURCES:
        parser.error(f"choose the source configuration: --source run_a|run_b or {ENVIRONMENT}=run_a|run_b")
    return args


def main():
    args = parse_args()
    plan = read_json(args.plan)
    previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        execute(plan, args.source, work=args.work_dir, wait=not args.no_wait, dry_run=args.dry_run)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
