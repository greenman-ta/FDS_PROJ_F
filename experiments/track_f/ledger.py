"""Atomic attempt ledger and restart-safe sequential command execution."""

import csv
import hashlib
import json
import os
import signal
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["attempt_id", "mode", "phase", "experiment_id", "seed", "started_utc",
          "ended_utc", "wall_seconds", "allocated_gpu_hours", "status", "decision",
          "code_revision", "diff_sha256", "source_snapshot", "plan_sha256", "command", "log_path",
          "results_path", "consumed_targets", "replayed_targets", "segments"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as file:
                self.rows = list(csv.DictReader(file))
        for row in self.rows:
            if row["status"] == "started":
                row.update(status="interrupted", decision="recovered_open_attempt",
                           ended_utc="", wall_seconds="", allocated_gpu_hours="")
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        os.replace(temporary, self.path)

    def start(self, **fields):
        row = dict.fromkeys(FIELDS, "")
        row.update(attempt_id=uuid.uuid4().hex, started_utc=utc(), status="started", **fields)
        self.rows.append(row)
        self.save()
        return row

    def finish(self, row, status, seconds, *, allocated_gpu, decision):
        row.update(ended_utc=utc(), status=status, wall_seconds=seconds,
                   allocated_gpu_hours=seconds / 3600 if allocated_gpu else 0,
                   decision=decision)
        self.save()


def run_command(command, log_path, cwd):
    """Run one child process; preserve its log and stop its process group on interruption."""
    with Path(log_path).open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            return child.wait()
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            raise


class Workflow:
    def __init__(self, root, repo, mode, plan, *, executor=run_command, allocated_gpu=True):
        self.root, self.repo = Path(root), Path(repo)
        self.root.mkdir(parents=True, exist_ok=True)
        self.mode, self.plan, self.executor = mode, plan, executor
        self.allocated_gpu = allocated_gpu
        self.state_path = self.root / "state.json"
        self.state = read_json(self.state_path) if self.state_path.exists() else {"phases": {}}
        self.state.setdefault("work_root", str(self.root.resolve()))
        self.ledger = Ledger(self.root / "ledger.csv")
        from experiments.track_f.provenance import snapshot_source
        self.revision, self.diff_hash, self.source_snapshot = snapshot_source(repo, self.root)
        self.plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()

    def phase(self, name, command_factory, *, training_dir=None, experiment_id="", attempts=1):
        """Skip completed work; retry training only, preserving every attempt."""
        old = self.state["phases"].get(name)
        if old and old["status"] == "completed":
            if not Path(old["result_path"]).is_file():
                raise FileNotFoundError(f"Completed phase lost its evidence: {name}")
            return read_json(old["result_path"])
        for number in range(attempts):
            attempt_dir = self.root / "attempts" / f"{name}_{uuid.uuid4().hex}"
            attempt_dir.mkdir(parents=True)
            row = self.ledger.start(mode=self.mode, phase=name, experiment_id=experiment_id,
                                    seed=self.plan.get("seed", 1337), code_revision=self.revision,
                                    diff_sha256=self.diff_hash, source_snapshot=self.source_snapshot, plan_sha256=self.plan_hash,
                                    command="pending", log_path=str(attempt_dir / "stdout.log"),
                                    results_path=str(self.repo / "results/track_f"))
            print(f"Starting {name}, attempt {number + 1}/{attempts}; log: {row['log_path']}", flush=True)
            prior_segments = set()
            if training_dir is not None:
                from experiments.evaluate.analysis.training_evidence import jsonl, training_evidence
                prior_segments = {r.get("segment_id") for r in jsonl(Path(training_dir) / "execution.jsonl")}
            started = time.monotonic()
            try:
                atomic_json(attempt_dir / "plan.json", self.plan)
                command = command_factory(attempt_dir)
                row["command"] = json.dumps(command)
                self.ledger.save()
                code = self.executor(command, attempt_dir / "stdout.log", self.repo)
                if code:
                    raise subprocess.CalledProcessError(code, command)
                result_path = attempt_dir / "result.json"
                if not result_path.exists():
                    raise FileNotFoundError(f"Phase did not publish result.json: {name}")
                result = read_json(result_path)
            except BaseException as exc:
                if training_dir is not None:
                    current = {r.get("segment_id") for r in jsonl(Path(training_dir) / "execution.jsonl")}
                    measured = training_evidence(training_dir, only_segments=current - prior_segments)
                    row.update({key: measured[key] for key in ("consumed_targets", "replayed_targets", "segments")})
                print(f"Stopped {name}: {type(exc).__name__}: {exc}; log: {row['log_path']}", flush=True)
                interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
                can_resume = (not interrupted and training_dir is not None
                              and (Path(training_dir) / "checkpoints/latest.pt").is_file()
                              and number + 1 < attempts)
                self.ledger.finish(row, "interrupted" if interrupted else "failed",
                                   time.monotonic() - started, allocated_gpu=self.allocated_gpu,
                                   decision="resume" if can_resume else "stop")
                self.state["phases"][name] = {"status": row["status"], "attempt_id": row["attempt_id"]}
                atomic_json(self.state_path, self.state)
                if can_resume:
                    continue
                raise
            else:
                if training_dir is not None:
                    current = {r.get("segment_id") for r in jsonl(Path(training_dir) / "execution.jsonl")}
                    measured = training_evidence(training_dir, only_segments=current - prior_segments)
                    row.update({key: measured[key] for key in ("consumed_targets", "replayed_targets", "segments")})
                row.update({key: result[key] for key in ("consumed_targets", "replayed_targets", "segments") if key in result and training_dir is None})
                self.ledger.finish(row, "completed", time.monotonic() - started,
                                   allocated_gpu=self.allocated_gpu, decision="continue")
                self.state["phases"][name] = {"status": "completed", "result_path": str(result_path),
                                             "attempt_id": row["attempt_id"]}
                atomic_json(self.state_path, self.state)
                return result
