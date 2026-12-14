"""Post-hoc MultiBLiMP-ita curves for Track F, run after the main workflow with its own ledger rows.

The script waits for the Track F workflow lock, refuses to run unless the full
workflow completed, and reuses Workflow (attempts, ledger, state, provenance).
The packaged results/track_f bundle is left untouched: post-hoc outputs, a ledger
snapshot and their own SHA256SUMS go to results/track_f/post_hoc/multiblimp_ita.
See docs/TRACK_F_POSTHOC_MULTIBLIMP.md: this is an exploratory analysis declared
after the FAQ diagnostic, not part of the pre-registered protocol.
"""

import argparse
import fcntl
import shutil
import signal
import sys
from pathlib import Path

from experiments.run_track_f import validate_plan
from experiments.track_f.ledger import Workflow, atomic_json, read_json
from experiments.track_f.posthoc_multiblimp_job import OUTPUT, PHASE_PREFIX, SUMMARY_PHASE

REPO = Path(__file__).resolve().parents[2]
MODE = "posthoc_multiblimp"
JOB = "experiments.track_f.posthoc_multiblimp_job"


def phase_plan(plan):
    """Original model once, then every permanent milestone of A and B, then the summary."""
    steps = [(PHASE_PREFIX + "baseline", {"role": "baseline", "milestone": None})]
    for role in ("run_a", "run_b"):
        steps.extend((f"{PHASE_PREFIX}{role}_{milestone}", {"role": role, "milestone": milestone})
                     for milestone in plan["benchmark_milestones"])
    steps.append((SUMMARY_PHASE, {"action": "summary"}))
    return steps


def execute(plan, *, repo=REPO, work=None, executor=None, wait=True, dry_run=False):
    validate_plan(plan, "full")
    repo = Path(repo)
    work = Path(work or repo / "runs/track_f").resolve()
    steps = phase_plan(plan)
    if dry_run:
        for name, settings in steps:
            print({"phase": name, **settings})
        return steps
    with (work / ".workflow.lock").open("a") as lock:
        print("Waiting for the Track F workflow to release its lock...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Read state only after the lock: the main workflow may still be writing it.
        state = read_json(work / "state.json")
        if state["phases"].get("package", {}).get("status") != "completed":
            raise SystemExit("The full Track F workflow did not complete; post-hoc evaluation not started")
        frozen = work / "full_plan.json"
        if not frozen.exists() or read_json(frozen) != plan:
            raise SystemExit("Use the frozen full plan for the post-hoc evaluation")
        kwargs = {"executor": executor} if executor is not None else {}
        flow = Workflow(work, repo, MODE, plan, **kwargs)
        output = (repo / OUTPUT).resolve()
        print(f"Post-hoc results: {output}", flush=True)
        for name, settings in steps:
            def make_command(attempt, settings=settings):
                spec = {"repo": str(repo), "work": str(work), "attempt": str(attempt), "plan": plan, **settings}
                atomic_json(attempt / "spec.json", spec)
                python = repo / ".venv/bin/python"
                return [str(python) if python.exists() else sys.executable, "-m", JOB, "--spec", str(attempt / "spec.json")]
            flow.phase(name, make_command, experiment_id=plan["experiment_ids"].get(settings.get("role"), ""))
        finalize(output, work)
        print(f"Post-hoc results: {output}", flush=True)
        return flow.state


def finalize(output, work):
    """Snapshot the ledger after every post-hoc attempt closed, then checksum the folder."""
    from experiments.evaluate.analysis.track_f_bundle import write_checksums
    shutil.copyfile(Path(work) / "ledger.csv", Path(output) / "ledger.csv")
    write_checksums(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wait", action="store_true", help="Fail instead of waiting if the workflow is active")
    args = parser.parse_args()
    plan = read_json(args.plan)
    previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        execute(plan, work=args.work_dir, wait=not args.no_wait, dry_run=args.dry_run)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
