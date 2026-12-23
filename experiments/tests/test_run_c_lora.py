"""Run C (LoRA on run A's or B's configuration): adapters, optimizer, real tiny CPU training, summary, orchestration."""

import copy
import fcntl
import json
import math
import shutil
import tarfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from model import MiniPLE, MiniPLEConfig
from validation_reference import sha256_file
from experiments.evaluate.protocol import load_protocol
from experiments.training import run as trainer
from experiments.training import run_lora
from experiments.training.lora import inject_lora, merge_state_dict, parameter_inventory
from experiments.training.lora_muon import LoRAMuon
from experiments.track_f import run_c_lora as orchestrator
from experiments.track_f import run_c_lora_job as job
from experiments.track_f.ledger import Ledger, atomic_json, read_json

REPO = Path(__file__).resolve().parents[2]
TINY = dict(n_layers=2, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1, head_dim=4, ple_dim=2,
            attention_pattern='GL', attn_backend='sdpa', loss_backend='chunked')
IDS = {'baseline': 'exp_baseline', 'run_a': 'exp_run_a', 'run_b': 'exp_run_b', 'pilot': 'exp_pilot'}
HOOKS = ('load_initial_model', 'build_training_optimizer', 'publish_permanent_checkpoint', 'save_checkpoint_atomically')


def tiny_spec(rank=2, alpha=4):
    spec = job.load_spec()
    return {**spec, 'lora': {**spec['lora'], 'rank': rank, 'alpha': alpha}}


def test_real_model_inventory_is_within_the_size_band():
    with torch.device('meta'):
        model = MiniPLE(MiniPLEConfig())
        lora = job.load_spec()['lora']
        inject_lora(model, rank=lora['rank'], alpha=lora['alpha'])
    inventory = parameter_inventory(model)
    assert inventory == {'trainable': 11_501_568, 'total_during_training': 157_997_584,
                         'adapter': 11_501_568, 'deployed_merged': 146_496_016}
    assert abs(inventory['total_during_training'] - 146_496_016) <= 0.1 * 146_496_016


def test_adapters_start_at_the_base_and_merge_exactly():
    torch.manual_seed(0)
    model = MiniPLE(MiniPLEConfig(**TINY)); reference = copy.deepcopy(model)
    wrapped = inject_lora(model, rank=2, alpha=4)
    assert len(wrapped) == 2 * 4
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {
        f'{name}.{suffix}' for name in wrapped for suffix in ('lora_A', 'lora_B')}
    tokens = torch.randint(0, 100, (2, 9))
    assert torch.equal(model(tokens, return_logits=True)['logits'], reference(tokens, return_logits=True)['logits'])
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('lora_B'):
                parameter.normal_(0, .1)
    plain = MiniPLE(MiniPLEConfig(**TINY))
    plain.load_state_dict(merge_state_dict(model.state_dict(), scaling=2.0), strict=True)
    torch.testing.assert_close(plain(tokens, return_logits=True)['logits'], model(tokens, return_logits=True)['logits'],
                               rtol=0, atol=1e-5)


def test_lora_muon_uses_the_declared_muon_group():
    torch.manual_seed(0)
    model = MiniPLE(MiniPLEConfig(**TINY))
    with torch.no_grad():  # a trained-like base: fresh MiniPLE zeroes out_proj/fc2, which blocks some gradients
        for parameter in model.parameters():
            parameter.normal_(0, .1)
    inject_lora(model, rank=2, alpha=4)
    optimizer = LoRAMuon(model, muon_lr=8e-4, weight_decay=.1, momentum=.95, ns_steps=5)
    group = optimizer.param_groups[0]
    assert len(optimizer.param_groups) == 1 and group['kind'] == 'muon' and group['scaling'] == 'moonlight_0.2_sqrt_max'
    splits = dict(zip(group['param_names'], group['splits']))
    assert splits['blocks.0.attn.qkv_proj.lora_B'] == [8, 4, 4] and splits['blocks.0.attn.qkv_proj.lora_A'] == [2]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tokens = torch.randint(0, 100, (2, 9))
    model(tokens[:, :-1], tokens[:, 1:]).backward()
    optimizer.step()
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all()
        if name.endswith('lora_B'):
            assert not torch.equal(parameter, before[name])
        elif not name.endswith('lora_A'):
            assert torch.equal(parameter, before[name])  # frozen base untouched
    restored = LoRAMuon(model, muon_lr=8e-4, weight_decay=.1)
    restored.load_state_dict(optimizer.state_dict())
    other = LoRAMuon(model, muon_lr=1e-3, weight_decay=.1)
    with pytest.raises(ValueError, match='initial_lr'):
        other.load_state_dict(optimizer.state_dict())
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    with pytest.raises(ValueError, match='Only LoRA adapters'):
        LoRAMuon(model, muon_lr=8e-4, weight_decay=.1)


def source_config(work, source):
    template = 'cpt_it75_en25' if source == 'run_b' else 'cpt_it100'
    config = json.loads((REPO / f'experiments/training/configs/{template}.template.json').read_text())
    config.update(experiment_id=IDS[source], base_checkpoint=str(work / 'base.pt'), base_checkpoint_sha256='a' * 64,
                  inherited_training_tokens=49_999_872_000, corpus_dir=str(work / 'corpus'),
                  english_data_dir=str(REPO / 'baselines/validation'),
                  evaluation_protocol=str(REPO / 'experiments/evaluate/configs/evaluation_protocol.json'),
                  training_objective='full_vocabulary', final_budget=1_500_000_000, micro_batch_size=20,
                  max_update_targets=163_840, grad_clip=1.0, warmup_targets=5_000_000, cooldown_targets=450_000_000)
    config['optimizer'].update(weight_decay=.1, beta1=.9, beta2=.95, muon_momentum=.95, muon_ns_steps=5)
    return config


@pytest.mark.parametrize('chosen, english, identity', [('run_a', False, 'exp03_c_lora_r64_it100_s1337'),
                                                       ('run_b', True, 'exp03_c_lora_r64_it75_en25_s1337')])
def test_resolve_copies_the_chosen_run_and_changes_only_identity_adapters_and_pilot_budget(tmp_path, chosen, english, identity):
    source = source_config(tmp_path, chosen)
    atomic_json(tmp_path / f'training/{chosen}/resolved_config.json', source)
    plan = job.c_plan({'experiment_ids': IDS}, job.load_spec(), chosen)
    full = read_json(job.resolve(REPO, tmp_path, plan, 'run_c')['config'])
    assert {k for k in set(full) | set(source) if full.get(k) != source.get(k)} == {'experiment_id', 'lora'}
    assert full['experiment_id'] == identity and full['include_english'] is english
    assert full['lora']['rank'] == 64 and full['optimizer']['muon_lr'] == 8e-4
    pilot = read_json(job.resolve(REPO, tmp_path, plan, 'pilot_c')['config'])
    assert {k for k in set(pilot) | set(source) if pilot.get(k) != source.get(k)} == {
        'experiment_id', 'lora', 'final_budget', 'warmup_targets', 'cooldown_targets'}
    assert (pilot['final_budget'], pilot['warmup_targets'], pilot['cooldown_targets']) == (20_000_000, 66_667, 6_000_000)
    (tmp_path / 'training/run_c').mkdir(parents=True)
    changed = job.c_plan({'experiment_ids': IDS}, tiny_spec(rank=8), chosen)
    with pytest.raises(ValueError, match='started run'):
        job.resolve(REPO, tmp_path, changed, 'run_c')
    atomic_json(tmp_path / f'training/{chosen}/resolved_config.json', {**source, 'include_english': not english})
    with pytest.raises(ValueError, match='declared mixture'):
        job.resolve(REPO, tmp_path, plan, 'pilot_c')
    with pytest.raises(ValueError, match='source must be'):
        job.c_plan({'experiment_ids': IDS}, job.load_spec(), 'B')


class World:
    """Tiny real CPU training fixture, following test_cpu_report_integration."""

    def __init__(self, root):
        torch.set_num_threads(1)
        self.repo = root / 'repo'; self.repo.mkdir()
        shutil.copytree(REPO / 'templates', self.repo / 'templates')
        for name in ('TRACK_F_RUN_C_LORA.md', 'TRACK_F_POSTHOC_MULTIBLIMP.md'):
            (self.repo / 'docs').mkdir(exist_ok=True); shutil.copyfile(REPO / 'docs' / name, self.repo / 'docs' / name)
        self.work = self.repo / 'runs/track_f'; self.work.mkdir(parents=True)
        self.protocol = load_protocol()
        torch.manual_seed(0)
        model = MiniPLE(MiniPLEConfig(**TINY))
        self.base = self.work / 'base.pt'
        torch.save({'model': model.state_dict(), 'model_config': asdict(model.cfg), 'step': 0}, self.base)
        self.base_hash = sha256_file(self.base)
        protocol_path = self.work / 'fixture_protocol.json'; atomic_json(protocol_path, self.protocol)
        corpus = self.work / 'corpus'
        for language in ('it', 'en'):
            folder = corpus / language / 'tokens'; folder.mkdir(parents=True)
            tokenizer = folder / 'tokenizer.json'; shutil.copyfile(REPO / 'baselines/validation/tokenizer.json', tokenizer)
            binary = folder / f'train_{language}.bin'; (np.arange(4097) % 31).astype(np.uint16).tofile(binary)
            atomic_json(folder / 'metadata.json', {'dataset': {'name': 'synthetic CPU fixture', 'revision': 'fixture'},
                        'packing': {'dtype': 'uint16', 'extra_next_token_label': True},
                        'tokenizer': {'local_file': 'tokenizer.json', 'sha256': sha256_file(tokenizer)},
                        'split_files': {'train': binary.name}, 'requested_tokens': {'train': 4096},
                        'file_sha256': {binary.name: sha256_file(binary)}})
            atomic_json(corpus / language / 'screening.json', {'method': 'synthetic_fixture_not_real_corpus', 'documents_checked': 1})
        (np.arange(4000) % 29).astype(np.uint16).tofile(corpus / 'it/tokens/val_it.bin')
        config = json.loads((REPO / 'experiments/training/configs/cpt_it100.template.json').read_text())
        config.update(base_checkpoint=str(self.base), base_checkpoint_sha256=self.base_hash,
                      inherited_training_tokens=49_999_872_000, corpus_dir=str(corpus),
                      english_data_dir=str(REPO / 'baselines/validation'), evaluation_protocol=str(protocol_path),
                      device='cpu', dtype='fp32', attn_backend='sdpa', loss_backend='chunked',
                      training_objective='full_vocabulary', final_budget=64, micro_batch_size=1, max_update_targets=8,
                      recovery_interval=16, monitoring_interval=16, permanent_interval=32, warmup_targets=8,
                      cooldown_targets=16, grad_clip=1.0)
        config['optimizer'].update(weight_decay=.1, beta1=.9, beta2=.95, muon_momentum=.95, muon_ns_steps=5)
        self.config = config
        self.state = {'phases': {}, 'work_root': str(self.work)}

    def monitor(self, model, **kwargs):
        return {lang: {'language': lang, 'split': 'dev' if lang == 'it' else 'frozen', 'loss': 1.5,
                       'perplexity': math.exp(1.5), 'evaluated_targets': 2_000_000 if lang == 'it' else 262144,
                       'data_sha256': lang + '_fixture', 'protocol_id': self.protocol['protocol_id'],
                       'full_vocabulary': True, 'dtype': 'torch.float32', 'backend': 'chunked'} for lang in ('it', 'en')}

    def train(self, directory, config, *, interrupt_at=None):
        if interrupt_at is None:
            trainer.launch_fresh_run(config, directory, monitor=self.monitor)
            return
        original = trainer.handle_training_update
        def interrupted(update, **kwargs):
            original(update, **kwargs)
            if update['consumed_tokens']['total'] == interrupt_at:
                raise InterruptedError('CPU fixture interruption')
        with patch.object(trainer, 'handle_training_update', side_effect=interrupted):
            with pytest.raises(InterruptedError):
                trainer.launch_fresh_run(config, directory, monitor=self.monitor)
        trainer.launch_resume_run(directory, monitor=self.monitor)

    def phase(self, name, result):
        path = self.work / 'attempts' / name / 'result.json'; atomic_json(path, result)
        self.state['phases'][name] = {'status': 'completed', 'result_path': str(path)}
        atomic_json(self.work / 'state.json', self.state)


def install_hooks(monkeypatch, config):
    for name in HOOKS:  # monkeypatch restores the trainer after the test
        monkeypatch.setattr(trainer, name, getattr(trainer, name))
    run_lora.install(config['lora'], config)


def evaluation_report(world, directory, experiment_id, checkpoint, digest):
    protocol = world.protocol
    losses = {lang: {'loss': 2.0 if digest == world.base_hash else 1.5, 'perplexity': math.exp(1.5),
                     'validation_sha256': lang + '_fixture',
                     ('evaluated_targets' if lang == 'it' else 'validation_tokens'): 2_000_000 if lang == 'it' else 262144,
                     'device': 'cpu', 'dtype': 'torch.float32', 'attention_backend': 'sdpa', 'loss_backend': 'chunked'}
              for lang in ('it', 'en')}
    execution = {lang: {'split': 'dev' if lang == 'it' else 'frozen', 'data_sha256': lang + '_fixture',
                        'evaluated_targets': 2_000_000 if lang == 'it' else 262144,
                        **{key: losses[lang][key] for key in ('device', 'dtype', 'attention_backend', 'loss_backend')}}
                 for lang in ('it', 'en')}
    report = {'experiment_id': experiment_id, 'run_id': directory.parent.name, 'evaluation_kind': 'scientific_full',
              'checkpoint': str(checkpoint), 'checkpoint_sha256': digest, 'tokenizer_sha256': 'fixture_tokenizer',
              'protocol_id': protocol['protocol_id'], 'loss': losses, 'loss_execution': execution}
    for lang in ('it', 'en'):
        report[lang] = {'results': {task['task']: {metric: .4 for metric in task['scoring']} for task in protocol['benchmark_tasks'][lang]},
                        'raw_results': {'n-samples': {task['task']: {'effective': 2} for task in protocol['benchmark_tasks'][lang]}}}
    atomic_json(directory / 'evaluation.json', report)
    atomic_json(directory / 'run.json', {'status': 'completed', **{k: report[k] for k in ('experiment_id', 'run_id', 'evaluation_kind', 'checkpoint_sha256')}})


def test_tiny_lora_training_resumes_exactly_merges_and_passes_the_gate(tmp_path, monkeypatch):
    world = World(tmp_path)
    plan = job.c_plan({'experiment_ids': IDS, 'benchmark_milestones': [32, 64]}, tiny_spec(), 'run_b')
    atomic_json(world.work / 'training/run_b/resolved_config.json', {**world.config, 'experiment_id': IDS['run_b'], 'include_english': True})
    config = read_json(job.resolve(world.repo, world.work, plan, 'run_c')['config'])
    install_hooks(monkeypatch, config)
    world.train(world.work / 'training/reference_c', config)
    world.train(world.work / 'training/pilot_c', config, interrupt_at=24)
    straight, resumed = (world.work / 'training' / name for name in ('reference_c', 'pilot_c'))
    for run in (straight, resumed):
        registry = read_json(run / 'checkpoints.json')
        assert [e['requested_milestone_tokens'] for e in registry['checkpoints']] == [32, 64]
        for entry in registry['checkpoints']:
            path = run / entry['path']
            state = torch.load(path, map_location='cpu', weights_only=False)
            assert not any(key.endswith(('lora_A', 'lora_B')) for key in state['model'])
            plain = MiniPLE(MiniPLEConfig.from_checkpoint(state['model_config']))
            plain.load_state_dict(state['model'], strict=True)
            adapters = torch.load(run / 'checkpoints/adapters' / path.name, map_location='cpu', weights_only=False)
            assert adapters['merged_checkpoint_sha256'] == sha256_file(path) and adapters['base_checkpoint_sha256'] == world.base_hash
        latest = torch.load(run / 'checkpoints/latest.pt', map_location='cpu', weights_only=False)
        assert any(key.endswith('lora_A') for key in latest['model']) and latest['optimizer']['lora_muon_version'] == 1
        assert not any(key.endswith('lora_A') for key in torch.load(run / 'checkpoints/best.pt', weights_only=False)['model'])
    final = {run: torch.load(run / read_json(run / 'checkpoints.json')['checkpoints'][-1]['path'], weights_only=False)['model']
             for run in (straight, resumed)}
    assert final[straight].keys() == final[resumed].keys()
    assert all(torch.equal(final[straight][key], final[resumed][key]) for key in final[straight])
    base = torch.load(world.base, weights_only=False)['model']
    targets = ('qkv_proj.weight', 'attn.out_proj.weight', 'fc1.weight', 'fc2.weight')
    changed = {key for key in base if not torch.equal(base[key], final[resumed][key])}
    assert changed and all(key.endswith(targets) for key in changed)  # only adapted projections moved
    from scripts.evaluate import MiniPLEHarness
    harness = MiniPLEHarness(checkpoint=resumed / read_json(resumed / 'checkpoints.json')['checkpoints'][-1]['path'],
                             data_dir=REPO / 'baselines/validation', batch_size=1)
    assert harness.step == 8
    directory = world.work / 'attempts/eval_baseline/evaluation'
    evaluation_report(world, directory, IDS['baseline'], world.base, world.base_hash)
    world.phase('eval_baseline', {'evaluation_dir': str(directory)})
    gate = job.run_gate(world.work, plan, device=torch.device('cpu'))
    assert all(gate['checks'].values()) and gate['merge_check']['abs_difference'] <= 1e-4
    assert gate['replayed_targets'] > 0 and gate['segments'] == 2


@pytest.mark.parametrize('chosen', ['run_a', 'run_b'])
def test_summary_and_package_for_original_a_b_c(tmp_path, monkeypatch, chosen):
    from experiments.track_f.posthoc_multiblimp_job import PHASE_PREFIX, build_report, load_config
    world = World(tmp_path)
    plan = job.c_plan({'experiment_ids': IDS, 'benchmark_milestones': [32, 64],
                       'demo_prompts': ['Synthetic prompt']}, tiny_spec(), chosen)
    for role, english in (('run_a', False), ('run_b', True)):
        world.train(world.work / 'training' / role, {**world.config, 'experiment_id': IDS[role], 'include_english': english})
    config = read_json(job.resolve(world.repo, world.work, plan, 'run_c')['config'])
    install_hooks(monkeypatch, config)
    world.train(world.work / 'training/run_c', config)
    ids, blimp = plan['experiment_ids'], load_config()
    checkpoints = {('baseline', None): world.base}
    for role in ('run_a', 'run_b', 'run_c'):
        for entry in read_json(world.work / 'training' / role / 'checkpoints.json')['checkpoints']:
            checkpoints[(role, entry['requested_milestone_tokens'])] = world.work / 'training' / role / entry['path']
    for (role, milestone), checkpoint in checkpoints.items():
        digest = sha256_file(checkpoint)
        name = 'eval_baseline' if role == 'baseline' else f'eval_{role}_{milestone}'
        directory = world.work / 'attempts' / name / 'evaluation'
        evaluation_report(world, directory, ids[role], checkpoint, digest)
        world.phase(name, {'evaluation_dir': str(directory)})
        acc = .6 + (0 if role == 'baseline' else milestone / 1000)
        metrics = {'acc,none': acc, 'acc_stderr,none': .01, 'acc_norm,none': acc, 'acc_norm_stderr,none': .01}
        result = {'results': {'multiblimp_ita': metrics}, 'n-samples': {'multiblimp_ita': {'effective': 10}}}
        report = build_report(experiment_id=ids[role], run_id=name, checkpoint=checkpoint, checkpoint_sha256=digest,
                              config=blimp, config_sha256='0' * 64, result=result, truncated=0, step=1, seconds=0.)
        path = world.work / 'attempts' / f'blimp_{name}' / 'evaluation.json'; atomic_json(path, report)
        blimp_phase = (PHASE_PREFIX + 'baseline' if role == 'baseline' else
                       f'multiblimp_run_c_{milestone}' if role == 'run_c' else f'{PHASE_PREFIX}{role}_{milestone}')
        world.phase(blimp_phase, {'evaluation_path': str(path), 'acc': acc})
        if milestone in (None, 64):
            test = world.work / 'attempts' / f'test_{role}' / 'evaluation'
            atomic_json(test / 'italian_test_loss.json', {'loss': 1.4, 'perplexity': math.exp(1.4),
                                                          'evaluated_targets': 5_000_000, 'checkpoint_sha256': digest})
            world.phase(f'test_{role}', {'evaluation_dir': str(test)})
    demo = world.work / 'demo_c.json'
    atomic_json(demo, [{'run_role': 'run_c', 'prompt': 'Synthetic prompt', 'continuations': ['Synthetic output']}])
    world.phase('demo_c', {'generations_path': str(demo)})
    world.phase('gate_c', {'checks': {'resume_demonstrated': True}})
    atomic_json(world.work / 'run_c_gate.json', {'checks': {'resume_demonstrated': True}})
    job.resolve(world.repo, world.work, plan, 'pilot_c')
    ledger = Ledger(world.work / 'ledger.csv')
    row = ledger.start(mode='run_c_lora', phase='synthetic', code_revision='fixture')
    ledger.finish(row, 'completed', 3600, allocated_gpu=True, decision='continue')
    attempt = world.work / 'attempts/summary_c'; attempt.mkdir(parents=True)
    result = job.summarize(world.repo, world.work, plan, attempt)
    output = Path(result['results_dir'])
    summary = read_json(output / 'summary.json')
    assert summary['source_run'] == chosen and read_json(world.work / 'configs/run_c.json')['include_english'] is (chosen == 'run_b')
    assert f"run {chosen[-1].upper()}'s configuration" in (output / 'TECHNICAL_REPORT.md').read_text()
    assert set(summary['final']) == {'baseline', 'run_a', 'run_b', 'run_c'}
    assert summary['final']['run_c']['multiblimp_acc'] == pytest.approx(.664)
    assert summary['parameters_run_c']['lora']['rank'] == 2 and summary['allocated_gpu_hours']['run_c_lora'] == pytest.approx(1.0)
    for name in ('TECHNICAL_REPORT.md', 'TRACK_F_RUN_C_LORA.md', 'run_c.json', 'demo/generations_run_c.json',
                 'tables/it_gain_vs_en_forgetting.csv', 'tables/training_curves.csv', 'tables/benchmark_metrics.csv',
                 'tables/multiblimp_ita.csv', 'tables/faq_by_checkpoint.csv', 'plots/multiblimp_acc.png',
                 'plots/curve_it_ce.png', 'plots/curve_en_ce.png', 'plots/it_gain_vs_en_forgetting.png'):
        assert (output / name).is_file(), name
    roles = {line.split(',')[0] for line in (output / 'tables/training_curves.csv').read_text().splitlines()[1:]}
    assert roles == {'baseline', 'run_a', 'run_b', 'run_c'}
    world.phase('summary_c', result)
    package_attempt = world.work / 'attempts/package_c'; package_attempt.mkdir(parents=True)
    packaged = job.package(world.repo, world.work, package_attempt)
    world.phase('package_c', packaged)
    orchestrator.finalize(world.repo, output, world.work, Path(world.state['phases']['package_c']['result_path']))
    final = read_json(world.state['phases']['package_c']['result_path'])
    assert final['sha256'] == sha256_file(Path(final['package']))
    with tarfile.open(final['package']) as archive:
        names = set(archive.getnames())
    assert 'results/track_f/extra/run_c_lora/TECHNICAL_REPORT.md' in names and 'runs/track_f/ledger.csv' in names
    assert any(name.startswith('runs/track_f/training/run_c/checkpoints/adapters/') for name in names)
    assert 'runs/track_f/attempts/eval_run_c_64/evaluation/evaluation.json' in names
    assert 'runs/track_f/attempts/test_run_c/evaluation/italian_test_loss.json' in names
    assert not any(name.startswith(('runs/track_f/attempts/eval_run_a_', 'runs/track_f/attempts/eval_baseline'))
                   for name in names)
    assert not any(name.endswith('.pt') and '/attempts/' in name for name in names)
    assert 'ledger.csv' in (output / 'SHA256SUMS').read_text()


def full_plan():
    value = json.loads((REPO / 'experiments/track_f/plan.template.json').read_text())
    value.update(warmup_targets=5_000_000, cooldown_targets=450_000_000, training_objective='full_vocabulary',
                 pilot_targets=20_000_000, pilot_approved=True, benchmark_milestones=[150_000_000, 1_500_000_000])
    return value


def finished(work, plan, package='completed'):
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work / 'full_plan.json', plan)
    atomic_json(work / 'state.json', {'phases': {'package': {'status': package, 'result_path': 'unused'}}})


def test_dry_run_puts_multiblimp_first_then_run_c(tmp_path):
    steps = [name for name, _ in orchestrator.execute(full_plan(), 'run_b', work=tmp_path, dry_run=True)]
    assert steps[:6] == ['posthoc_multiblimp_baseline'] + [f'posthoc_multiblimp_{r}_{m}' for r in ('run_a', 'run_b')
                                                            for m in (150_000_000, 1_500_000_000)] + ['posthoc_multiblimp_summary']
    assert steps[6:11] == ['resolve_pilot_c', 'train_pilot_c', 'gate_c', 'resolve_run_c', 'train_run_c']
    assert steps[-3:] == ['demo_c', 'summary_c', 'package_c'] and len(steps) == 6 + 5 + 2 + 1 + 2 + 3
    assert not any(tmp_path.iterdir())


def test_guards_refuse_before_the_workflow_is_done(tmp_path):
    finished(tmp_path, full_plan(), package='running')
    with pytest.raises(SystemExit, match='did not complete'):
        orchestrator.execute(full_plan(), 'run_b', work=tmp_path, wait=False)
    finished(tmp_path, full_plan())
    with pytest.raises(SystemExit, match='frozen full plan'):
        orchestrator.execute({**full_plan(), 'benchmark_milestones': [1_500_000_000]}, 'run_b', work=tmp_path, wait=False)
    atomic_json(tmp_path / 'run_c_source.json', {'source_run': 'run_a'})
    with pytest.raises(SystemExit, match='already started from run_a'):
        orchestrator.execute(full_plan(), 'run_b', work=tmp_path, wait=False)
    with (tmp_path / '.workflow.lock').open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            orchestrator.execute(full_plan(), 'run_b', work=tmp_path, wait=False)
    assert not (tmp_path / 'ledger.csv').exists()


def test_source_is_a_launch_parameter_or_an_environment_variable():
    assert orchestrator.parse_args(['--plan', 'p.json', '--source', 'run_a'], environ={}).source == 'run_a'
    assert orchestrator.parse_args(['--plan', 'p.json'], environ={'TRACK_F_RUN_C_SOURCE': 'run_b'}).source == 'run_b'
    assert orchestrator.parse_args(['--plan', 'p.json', '--source', 'run_a'],
                                   environ={'TRACK_F_RUN_C_SOURCE': 'run_b'}).source == 'run_a'
    for argv, environ in ((['--plan', 'p.json'], {}), (['--plan', 'p.json'], {'TRACK_F_RUN_C_SOURCE': 'B'}),
                          (['--plan', 'p.json', '--source', 'run_c'], {})):
        with pytest.raises(SystemExit):
            orchestrator.parse_args(argv, environ=environ)


def test_inert_workflow_order_ledger_and_restart(tmp_path):
    import subprocess
    plan = full_plan()
    repo = tmp_path / 'repo'; repo.mkdir(); (repo / 'README.md').write_text('fixture\n')
    git = ['git', '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid']
    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    subprocess.run(git + ['add', 'README.md'], cwd=repo, check=True)
    subprocess.run(git + ['commit', '-qm', 'fixture'], cwd=repo, check=True)
    work = repo / 'runs/track_f'; finished(work, plan)
    state = read_json(work / 'state.json')
    done = work / 'attempts/done/result.json'; atomic_json(done, {'already': True})
    state['phases']['posthoc_multiblimp_baseline'] = {'status': 'completed', 'result_path': str(done)}
    atomic_json(work / 'state.json', state)
    calls = []
    def executor(command, log, cwd):
        spec = read_json(command[-1]); attempt = Path(spec['attempt'])
        calls.append((attempt.name.rsplit('_', 1)[0], command[2]))
        result = {'ok': True}
        if spec.get('action') == 'summary':
            (Path(spec['repo']) / job.OUTPUT).mkdir(parents=True, exist_ok=True)
        if spec.get('action') == 'package':
            path = attempt / 'track_f_run_c.tar'
            with tarfile.open(path, 'w') as archive:
                archive.add(command[-1], arcname='spec.json')
            with tarfile.open(path) as archive:
                last = archive.getmembers()[-1]
            result = {'package': str(path), 'payload_data_end': last.offset_data + ((last.size + 511) // 512) * 512}
        atomic_json(attempt / 'result.json', result)
        return 0
    with patch.object(orchestrator.posthoc, 'finalize') as posthoc_finalize, \
         patch('experiments.track_f.artifacts.finalize_package', side_effect=lambda r, *a: {**r, 'sha256': 'x'}):
        orchestrator.execute(plan, 'run_b', repo=repo, work=work, executor=executor, wait=False)
        posthoc_finalize.assert_called_once()
    names = [name for name, _ in calls]
    assert 'posthoc_multiblimp_baseline' not in names  # completed by the post-hoc script: skipped
    assert names[:5] == [f'posthoc_multiblimp_{r}_{m}' for r in ('run_a', 'run_b')
                         for m in (150_000_000, 1_500_000_000)] + ['posthoc_multiblimp_summary']
    assert names[5:] == [name for name, _ in orchestrator.phase_plan(plan)]
    assert {module for name, module in calls if name.startswith('posthoc')} == {'experiments.track_f.posthoc_multiblimp_job'}
    assert {module for name, module in calls if not name.startswith('posthoc')} == {'experiments.track_f.run_c_lora_job'}
    ledger = (work / 'ledger.csv').read_text()
    assert ledger.count(',run_c_lora,') == len(orchestrator.phase_plan(plan)) and ledger.count(',posthoc_multiblimp,') == 5
    assert 'exp03_c_lora_r64_it75_en25_s1337' in ledger
    assert read_json(work / 'run_c_source.json')['source_run'] == 'run_b'
    assert (repo / job.OUTPUT / 'ledger.csv').is_file() and (repo / job.OUTPUT / 'SHA256SUMS').is_file()
    count = len(calls)
    with patch.object(orchestrator.posthoc, 'finalize'):
        orchestrator.execute(plan, 'run_b', repo=repo, work=work, executor=executor, wait=False)
    assert len(calls) == count
