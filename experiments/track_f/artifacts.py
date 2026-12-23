"""Finalize ledger snapshots and the downloadable package after attempts close."""

import csv
import json
import shutil
import tarfile
from pathlib import Path

from experiments.track_f.ledger import atomic_json, read_json


def finalize_results(repo, work):
    from experiments.evaluate.analysis.track_f_bundle import write_checksums
    output = Path(repo) / "results/track_f"
    draft_path = output / "result.draft.json"
    if not draft_path.exists():
        return
    shutil.copyfile(Path(work) / "ledger.csv", output / "ledger.csv")
    with (output / "ledger.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    draft = read_json(draft_path)
    unknown = [row['attempt_id'] for row in rows if row['allocated_gpu_hours'] == '']
    known = sum(float(row['allocated_gpu_hours']) for row in rows if row['allocated_gpu_hours'] != '')
    draft['limitations'] = [item for item in draft.get('limitations', []) if item != 'Some attempt costs unknown']
    if unknown:
        draft['limitations'].append('Some attempt costs unknown')
    draft['training']['all_attempts_gpu_hours'] = None if unknown else known
    draft['timing']['known_allocated_gpu_hours'] = known
    draft['timing']['attempts_with_unknown_cost'] = unknown
    draft['timing']['preprocessing_seconds'] = sum(float(row['wall_seconds']) for row in rows if row['phase'] == 'corpus' and row['wall_seconds'] != '')
    atomic_json(draft_path, draft)
    report = output / "TECHNICAL_REPORT.md"
    marker = '\n<!-- final-ledger -->\n'
    text = report.read_text().split(marker)[0]
    text += marker + f"\nFinal ledger snapshot: {known:.6f} known allocated GPU-hours; unknown-cost attempts: {unknown or 'none'}. "
    text += "The final ledger supersedes earlier snapshot totals above. Archive finalization overhead is outside the package-job timer.\n"
    report.write_text(text)
    write_checksums(output)


def finalize_package(result, repo, work, attempt):
    from validation_reference import sha256_file
    path = Path(result['package'])
    # Restore the original payload boundary if a previous finalization was interrupted.
    # The bulk payload is immutable; only its trailing evidence snapshot is replaced.
    with path.open('r+b') as file:
        file.truncate(result['payload_data_end'])
        file.seek(result['payload_data_end'])
        padding = 10240 - result['payload_data_end'] % 10240
        file.write(b'\0' * (padding if padding >= 1024 else padding + 10240))
    with tarfile.open(path, 'a') as archive:
        archive.add(Path(repo) / 'results/track_f', arcname='results/track_f')
        for name in ('ledger.csv', 'state.json'):
            archive.add(Path(work) / name, arcname='runs/track_f/' + name)
        archive.add(attempt, arcname='runs/track_f/' + Path(attempt).relative_to(work).as_posix())
    result['sha256'] = sha256_file(path)
    path.with_suffix(path.suffix + '.sha256').write_text(f"{result['sha256']}  {path.name}\n")
    return result
