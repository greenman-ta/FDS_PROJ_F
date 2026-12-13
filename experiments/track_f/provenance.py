"""Preserve executable source, explicit plan decisions, and the proposal ledger."""

import csv
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from experiments.track_f.ledger import atomic_json, read_json


def snapshot_source(repo, work):
    """Keep the revision, tracked diff and untracked source bytes used by attempts."""
    repo, work = Path(repo), Path(work)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    patch = subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=repo)
    names = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=repo).decode().split('\0')
    selected = []
    for name in sorted(set(names)):
        path = repo / name
        if not name or Path(name).parts[0] in ('baselines', 'data', 'runs', 'results') or not path.is_file():
            continue
        if path.suffix not in ('.py', '.sh', '.json', '.jsonl', '.yaml', '.yml', '.toml', '.md', '.txt', '.lock'):
            continue
        selected.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest = {'revision': revision, 'tracked_diff_sha256': hashlib.sha256(patch).hexdigest(), 'files': dict(selected)}
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    destination = work / 'provenance' / identity
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / 'source_manifest.json', manifest)
    (destination / 'source.patch').write_bytes(patch)
    archive_path = destination / 'source.tar'
    if not archive_path.exists():
        temporary = archive_path.with_suffix('.tar.tmp')
        with tarfile.open(temporary, 'w') as archive:
            for name, _ in selected:
                archive.add(repo / name, arcname=name)
        temporary.replace(archive_path)
    return revision, identity, str(destination)


def freeze_evaluation_contract(repo, work, plan):
    """Prevent post-baseline changes to prompts, data pins, IDs or demo selection."""
    protocol = Path(repo) / 'experiments/evaluate/configs/evaluation_protocol.json'
    contract = {key: plan[key] for key in ('seed', 'native_task', 'experiment_ids', 'demo_prompts')}
    contract['evaluation_protocol_sha256'] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    path = Path(work) / 'evaluation_contract.json'
    if path.exists() and read_json(path) != contract:
        raise ValueError('Evaluation contract changed after preparation started; use a separate workspace')
    atomic_json(path, contract)


def export_proposal(repo, work, plan):
    """Generate a reviewable proposal snapshot with every recorded attempt below it."""
    source = Path(repo) / 'docs/TRACK_F_PROPOSAL.md'
    if not source.exists():
        raise FileNotFoundError(source)
    output = Path(repo) / 'results/track_f'
    output.mkdir(parents=True, exist_ok=True)
    text = source.read_text().split('## Experiment ledger')[0]
    text += '## Experiment ledger\n\n'
    text += 'Resolved plan snapshot: [plan.json](plan.json). This snapshot is authoritative for runtime decisions.\n\n'
    text += '| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |\n'
    text += '|---|---|---:|---:|---:|---|---|\n'
    ledger_path = Path(work) / 'ledger.csv'
    if ledger_path.exists():
        with ledger_path.open(newline='', encoding='utf-8') as file:
            for row in csv.DictReader(file):
                tokens = row['consumed_targets'] or 'not recorded'
                if row['replayed_targets']:
                    tokens += f" (replayed {row['replayed_targets']})"
                text += (f"| {row['experiment_id'] or row['phase']} / {row['attempt_id'][:10]} | {row['mode']}: {row['phase']} | "
                         f"{row['seed']} | {tokens} | {row['allocated_gpu_hours'] or 'not recorded'} | "
                         f"{row['status']} | {row['decision']} |\n")
        shutil.copyfile(ledger_path, output / 'ledger.csv')
    text += '\nToken columns show the maximum logical CPT position reached in an attempt; replay is additional compute. '
    text += 'Do not sum logical positions across attempts. Full commands, source snapshots and timestamps are in ledger.csv and the work directory.\n'
    (output / 'PROPOSAL.md').write_text(text)
    atomic_json(output / 'plan.json', plan)
    return output / 'PROPOSAL.md'
