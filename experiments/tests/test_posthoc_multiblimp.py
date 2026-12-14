"""Post-hoc MultiBLiMP-ita: ordering, guards, report format and a tiny CPU harness run."""

import fcntl
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from experiments.track_f import posthoc_multiblimp as orchestrator
from experiments.track_f import posthoc_multiblimp_job as job
from experiments.track_f.ledger import atomic_json, read_json
from validation_reference import sha256_file

REPO = Path(__file__).resolve().parents[2]
MILESTONES = [150_000_000, 1_500_000_000]


def plan():
    value = json.loads((REPO / 'experiments/track_f/plan.template.json').read_text())
    value.update(warmup_targets=5_000_000, cooldown_targets=450_000_000,
                 training_objective='full_vocabulary', pilot_targets=50_000_000,
                 pilot_approved=True, benchmark_milestones=MILESTONES)
    return value


def finished_work(work, value, package='completed'):
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work / 'full_plan.json', value)
    atomic_json(work / 'state.json', {'phases': {'package': {'status': package, 'result_path': 'unused'}}})


def test_phase_order_dry_run_touches_nothing(tmp_path, capsys):
    steps = orchestrator.execute(plan(), work=tmp_path, dry_run=True)
    names = [name for name, _ in steps]
    assert names[0] == 'posthoc_multiblimp_baseline'
    assert names[1:3] == [f'posthoc_multiblimp_run_a_{m}' for m in MILESTONES]
    assert names[3:5] == [f'posthoc_multiblimp_run_b_{m}' for m in MILESTONES]
    assert names[-1] == job.SUMMARY_PHASE and len(names) == 6
    assert not any(tmp_path.iterdir())
    assert 'posthoc_multiblimp_summary' in capsys.readouterr().out


def test_config_matches_the_pinned_harness_task():
    config = job.load_config()
    assert config['harness_revision'] in (REPO / 'requirements-eval.txt').read_text()
    task = job.task_config(config)
    assert task['task'] == 'multiblimp_ita' and task['dataset_name'] == 'ita'
    assert task['dataset_kwargs']['revision'] == config['revision']
    assert task['doc_to_text'] == '' and task['target_delimiter'] == '' and task['doc_to_target'] == 0
    assert [m['metric'] for m in task['metric_list']] == ['acc', 'acc_norm']


@pytest.mark.parametrize('change', [{'label': 'confirmatory'}, {'revision': 'main'}, {'primary_metric': 'acc_norm'}])
def test_config_refuses_relabelling_or_unpinned_data(tmp_path, change):
    config = {**read_json(job.CONFIG), **change}
    atomic_json(tmp_path / 'config.json', config)
    with pytest.raises(ValueError):
        job.load_config(tmp_path / 'config.json')


def test_refuses_before_the_full_workflow_finished(tmp_path):
    finished_work(tmp_path, plan(), package='running')
    with pytest.raises(SystemExit, match='did not complete'):
        orchestrator.execute(plan(), work=tmp_path, wait=False)
    assert not (tmp_path / 'ledger.csv').exists()


def test_refuses_a_plan_other_than_the_frozen_one(tmp_path):
    finished_work(tmp_path, plan())
    changed = {**plan(), 'benchmark_milestones': [1_500_000_000]}
    with pytest.raises(SystemExit, match='frozen full plan'):
        orchestrator.execute(changed, work=tmp_path, wait=False)
    assert not (tmp_path / 'ledger.csv').exists()


def test_does_not_start_while_the_main_workflow_holds_the_lock(tmp_path):
    finished_work(tmp_path, plan())
    with (tmp_path / '.workflow.lock').open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            orchestrator.execute(plan(), work=tmp_path, wait=False)
    assert not (tmp_path / 'ledger.csv').exists()


def synthetic_result(acc):
    metrics = {'acc,none': acc, 'acc_stderr,none': 0.01, 'acc_norm,none': acc - 0.02,
               'acc_norm_stderr,none': 0.01, 'alias': 'multiblimp_ita'}
    return {'results': {'multiblimp_ita': metrics}, 'n-samples': {'multiblimp_ita': {'original': 10, 'effective': 10}},
            'configs': {'multiblimp_ita': {}}, 'versions': {'multiblimp_ita': 0}, 'n-shot': {'multiblimp_ita': 0}}


def fake_repo(tmp_path, value):
    """A git repo with the original checkpoint, two registries and an already packaged bundle."""
    repo = tmp_path / 'repo'
    (repo / 'docs').mkdir(parents=True)
    shutil.copyfile(REPO / 'docs/TRACK_F_POSTHOC_MULTIBLIMP.md', repo / 'docs/TRACK_F_POSTHOC_MULTIBLIMP.md')
    base = repo / 'baselines/50b/final_l3_mix.pt'; base.parent.mkdir(parents=True); base.write_bytes(b'original')
    work = repo / 'runs/track_f'
    for role, include_english in (('run_a', False), ('run_b', True)):
        directory = work / 'training' / role; (directory / 'checkpoints').mkdir(parents=True)
        entries = []
        for milestone in MILESTONES:
            path = directory / 'checkpoints' / f'{milestone}.pt'; path.write_bytes(f'{role}-{milestone}'.encode())
            english = milestone // 4 if include_english else 0
            entries.append({'path': f'checkpoints/{milestone}.pt', 'sha256': sha256_file(path),
                            'consumed_tokens': {'total': milestone, 'it': milestone - english, 'en': english},
                            'requested_milestone_tokens': milestone, 'is_final': milestone == MILESTONES[-1]})
        experiment = value['experiment_ids'][role]
        atomic_json(directory / 'checkpoints.json', {'schema_version': 1, 'experiment_id': experiment,
                                                     'run_id': role + '_run', 'checkpoints': entries})
        atomic_json(directory / 'resolved_config.json', {'experiment_id': experiment, 'final_budget': MILESTONES[-1],
                                                         'base_checkpoint_sha256': sha256_file(base)})
    bundle = repo / 'results/track_f'; bundle.mkdir(parents=True)
    (bundle / 'PROPOSAL.md').write_text('packaged proposal\n'); (bundle / 'SHA256SUMS').write_text('packaged sums\n')
    git = ['git', '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid']
    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    subprocess.run(git + ['add', 'docs'], cwd=repo, check=True)
    subprocess.run(git + ['commit', '-qm', 'fixture'], cwd=repo, check=True)
    finished_work(work, value)
    return repo, work


def test_end_to_end_with_existing_ledger_registry_and_reporting(tmp_path, monkeypatch):
    value = plan()
    repo, work = fake_repo(tmp_path, value)
    monkeypatch.chdir(repo)  # selected_checkpoint resolves the original model from the repo root
    scores = {}
    def fake_lm_eval(checkpoint, data_dir, config, limit=None):
        acc = 0.6 + 0.01 * len(scores); scores[Path(checkpoint).name + str(len(scores))] = acc
        return synthetic_result(acc), 0, 1
    monkeypatch.setattr(job, 'run_lm_eval', fake_lm_eval)
    calls = []
    def executor(command, log, cwd):
        calls.append(command)
        spec = read_json(command[-1])
        atomic_json(Path(spec['attempt']) / 'result.json', job.execute(spec))
        return 0
    orchestrator.execute(value, repo=repo, work=work, executor=executor, wait=False)
    output = repo / job.OUTPUT
    summary = read_json(output / 'summary.json')
    assert summary['analysis'] == 'post_hoc_exploratory' and len(summary['rows']) == 5
    assert set(summary['final_acc_minus_baseline']) == {'run_a', 'run_b'}
    for name in ('multiblimp_ita.csv', 'curve_acc.png', 'curve_acc_norm.png', 'ledger.csv', 'SHA256SUMS',
                 'TRACK_F_POSTHOC_MULTIBLIMP.md', 'posthoc_multiblimp.json'):
        assert (output / name).is_file(), name
    assert len(list((output / 'evaluations').glob('*.json'))) == 5
    rows = (output / 'multiblimp_ita.csv').read_text().splitlines()
    assert len(rows) == 1 + 5 * 2 and 'original_baseline' in rows[1]
    ledger = (output / 'ledger.csv').read_text()
    assert ledger.count('posthoc_multiblimp,') == 6 and 'running' not in ledger
    listed = (output / 'SHA256SUMS').read_text()
    assert 'ledger.csv' in listed and 'summary.json' in listed
    # The packaged bundle is left exactly as the main workflow closed it.
    assert (repo / 'results/track_f/PROPOSAL.md').read_text() == 'packaged proposal\n'
    assert (repo / 'results/track_f/SHA256SUMS').read_text() == 'packaged sums\n'
    # A restart skips completed evaluations.
    orchestrator.execute(value, repo=repo, work=work, executor=executor, wait=False)
    assert len(calls) == 6


def test_tiny_model_scores_empty_context_pairs_through_the_pinned_task(tmp_path, monkeypatch):
    """Real harness path on CPU; only the dataset download is replaced by three local pairs."""
    import datasets
    from model import MiniPLE, MiniPLEConfig
    torch.manual_seed(0)
    model = MiniPLE(MiniPLEConfig(n_layers=1, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1, head_dim=4,
                                  ple_dim=2, attention_pattern='G', attn_backend='sdpa', loss_backend='chunked'))
    checkpoint = tmp_path / 'tiny.pt'
    torch.save({'model': model.state_dict(), 'model_config': asdict(model.cfg), 'step': 0}, checkpoint)
    pairs = datasets.Dataset.from_dict({
        'sen': ['Il gatto dorme.', 'Noi siamo stanchi.', 'Le ragazze sono arrivate.'],
        'wrong_sen': ['Il gatto dormono.', 'Noi sono stanchi.', 'Le ragazze sono arrivato.']})
    requested = {}
    def local_dataset(path=None, name=None, **kwargs):
        requested.update(path=path, name=name, **kwargs)
        return datasets.DatasetDict({'train': pairs})
    monkeypatch.setattr(datasets, 'load_dataset', local_dataset)
    config = job.load_config()
    result, truncated, step = job.run_lm_eval(checkpoint, REPO / 'baselines/validation', config)
    assert requested == {'path': 'jumelet/multiblimp', 'name': 'ita', 'revision': config['revision']}
    metrics = result['results']['multiblimp_ita']
    assert 0 <= metrics['acc,none'] <= 1 and 0 <= metrics['acc_norm,none'] <= 1
    assert truncated == 0 and step == 1
    report = job.build_report(experiment_id='tiny', run_id='tiny', checkpoint=checkpoint, checkpoint_sha256='0' * 64,
                              config=config, config_sha256='0' * 64, result=result, truncated=truncated,
                              step=step, seconds=0.0)
    atomic_json(tmp_path / 'evaluation.json', json.loads(json.dumps(report, default=str)))
    from experiments.evaluate.analysis.collect_benchmarks import collect_benchmarks
    rows = collect_benchmarks([tmp_path / 'evaluation.json'], tmp_path / 'rows.csv')
    assert {(row['task'], row['metric'], row['n_examples']) for row in rows} == {
        ('multiblimp_ita', 'acc', 3), ('multiblimp_ita', 'acc_norm', 3)}
