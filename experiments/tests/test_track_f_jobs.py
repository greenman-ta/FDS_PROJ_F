"""Check real job interfaces and final evidence using small CPU files only."""
import csv
import json
import shutil
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from experiments.run_track_f import execute_workflow
from experiments.track_f.jobs import resolve_config, selected_checkpoint, execute, run_training
from experiments.track_f.ledger import Ledger, atomic_json, read_json
from experiments.track_f.provenance import snapshot_source, freeze_evaluation_contract, export_proposal
from experiments.track_f.artifacts import finalize_results, finalize_package
from validation_reference import sha256_file

REPO = Path(__file__).resolve().parents[2]


def plan():
    value = read_json(REPO / 'experiments/track_f/plan.template.json')
    value.update(pilot_approved=True, benchmark_milestones=[150_000_000, 1_500_000_000])
    return value


def test_resolved_templates_use_original_optimizer_and_confirmed_schedule(tmp_path):
    for role, expected in [('pilot',20_000_000),('run_a',1_500_000_000),('run_b',1_500_000_000)]:
        with patch('validation_reference.sha256_file',return_value='957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898'):
            path=resolve_config(REPO,tmp_path,plan(),role)['config']
        cfg=read_json(path)
        assert cfg['final_budget']==expected
        assert cfg['optimizer']['lr']==.0006 and cfg['optimizer']['muon_lr']==.0008
        assert cfg['optimizer']['weight_decay']==.1
        assert cfg['max_update_targets']==163840 and cfg['micro_batch_size']==20
        assert cfg['include_english']==(role=='run_b')
        assert cfg['warmup_targets']==(66667 if role=='pilot' else 5_000_000)
        assert cfg['cooldown_targets']==(6_000_000 if role=='pilot' else 450_000_000)
    (tmp_path/'training/run_a').mkdir(parents=True)
    changed=plan();changed['warmup_targets']=6_000_000
    with patch('validation_reference.sha256_file',return_value='957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898'):
        with pytest.raises(ValueError,match='Cannot change'):
            resolve_config(REPO,tmp_path,changed,'run_a')


def test_checkpoint_selection_checks_registry_hash(tmp_path):
    run=tmp_path/'training/run_a';run.mkdir(parents=True)
    weights=run/'final.pt';weights.write_bytes(b'fixture')
    atomic_json(run/'checkpoints.json',{'checkpoints':[{'path':'final.pt','sha256':sha256_file(weights),'is_final':True,'requested_milestone_tokens':150}]})
    assert selected_checkpoint(tmp_path,'run_a',150)==weights
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        selected_checkpoint(tmp_path,'run_a')


def test_started_training_never_restarts_from_zero(tmp_path):
    (tmp_path/'training/run_a').mkdir(parents=True)
    with pytest.raises(RuntimeError,match='no recovery'):
        run_training(tmp_path,'run_a')


def test_source_snapshot_and_frozen_contract(tmp_path):
    revision, identity, directory=snapshot_source(REPO,tmp_path)
    manifest=read_json(Path(directory)/'source_manifest.json')
    assert len(revision)==40 and len(identity)==64
    assert 'experiments/run_track_f.py' in manifest['files']
    with tarfile.open(Path(directory)/'source.tar') as archive:
        assert 'experiments/run_track_f.py' in archive.getnames()
    freeze_evaluation_contract(REPO,tmp_path,plan())
    changed=plan();changed['demo_prompts']=['Changed after seeing scores']
    with pytest.raises(ValueError,match='contract changed'):
        freeze_evaluation_contract(REPO,tmp_path,changed)


def test_full_workflow_inert_commands_order_and_resume(tmp_path,monkeypatch):
    # Use the actual source checkout for git provenance, but isolate final output writes.
    repo=tmp_path/'repo';repo.mkdir()
    shutil.copytree(REPO/'experiments/evaluate/configs',repo/'experiments/evaluate/configs')
    (repo/'docs').mkdir();shutil.copyfile(REPO/'docs/TRACK_F_PROPOSAL.md',repo/'docs/TRACK_F_PROPOSAL.md')
    work=repo/'runs/track_f';work.mkdir(parents=True)
    state={'phases':{}}
    for name in ('eval_baseline','pilot_summary'):
        path=work/(name+'.json');atomic_json(path,{})
        state['phases'][name]={'status':'completed','result_path':str(path)}
    atomic_json(work/'state.json',state)
    calls=[]
    def executor(command,log,cwd):
        spec=read_json(command[-1]);calls.append(spec['action']+':'+spec.get('role',''))
        atomic_json(log.parent/'result.json',{'fake_phase':spec['action'], 'sha256':'inert-package'})
        return 0
    monkeypatch.setattr('experiments.track_f.provenance.snapshot_source',lambda *args:('a'*40,'b'*64,'fixture-source'))
    execute_workflow('full',plan(),repo=repo,work=work,executor=executor)
    first=list(calls)
    assert calls.index('evaluate:run_a')<calls.index('train:run_b')
    assert calls[-3:]==['demo:','report:','package:']
    execute_workflow('full',plan(),repo=repo,work=work,executor=executor)
    assert calls==first
    ledger=list(csv.DictReader((work/'ledger.csv').open()))
    assert len(ledger)==len(first) and all(row['status']=='completed' for row in ledger)
    assert (repo/'results/track_f/PROPOSAL.md').exists()


def test_finalize_closed_ledger_and_archive_is_restartable(tmp_path):
    repo=tmp_path/'repo';work=repo/'runs/track_f';work.mkdir(parents=True)
    output=repo/'results/track_f';output.mkdir(parents=True)
    atomic_json(output/'result.draft.json',{'training':{},'timing':{},'limitations':['Some attempt costs unknown']})
    (output/'TECHNICAL_REPORT.md').write_text('# Fixture report\n')
    ledger=Ledger(work/'ledger.csv');row=ledger.start(mode='full',phase='package')
    ledger.finish(row,'completed',3600,allocated_gpu=True,decision='continue')
    atomic_json(work/'state.json',{'phases':{}})
    attempt=work/'attempts/package';attempt.mkdir(parents=True)
    (attempt/'stdout.log').write_text('fixture')
    payload=work/'final.pt';payload.write_bytes(b'weights')
    archive_path=work/'package.tar'
    with tarfile.open(archive_path,'w') as archive:archive.add(payload,arcname='final.pt')
    with tarfile.open(archive_path) as archive:
        last=archive.getmembers()[-1];end=last.offset_data+((last.size+511)//512)*512
    finalize_results(repo,work)
    draft=read_json(output/'result.draft.json')
    assert draft['training']['all_attempts_gpu_hours']==1
    assert 'Some attempt costs unknown' not in draft['limitations']
    result={'package':str(archive_path),'payload_data_end':end}
    for _ in range(2):
        value=finalize_package(dict(result),repo,work,attempt)
        assert value['sha256']==sha256_file(archive_path)
        with tarfile.open(archive_path) as archive:
            assert archive.getnames().count('results/track_f/ledger.csv')==1
            assert archive.extractfile('final.pt').read()==b'weights'


def test_parameter_inventory_convention():
    from model import MiniPLE
    with torch.device('meta'):model=MiniPLE()
    total=sum(p.numel() for p in model.parameters())
    assert total==146_496_016
    assert total-model.ple_embedding.weight.numel()+model.cfg.n_layers*model.cfg.ple_dim==108_748_432


def test_job_dispatch_reuses_existing_evaluation_test_and_demo(tmp_path,monkeypatch):
    from experiments.track_f import jobs
    work=tmp_path/'work';work.mkdir();attempt=work/'attempt';attempt.mkdir()
    checkpoint=tmp_path/'fixture.pt';checkpoint.write_bytes(b'fixture')
    calls=[]
    def command(args,**kwargs):
        calls.append(args)
        if kwargs.get('capture'):
            return json.dumps({'prompt':args[args.index('--prompt')+1],'continuations':['fixture']})
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(jobs,'command',command)
    monkeypatch.setattr(jobs,'selected_checkpoint',lambda *args:checkpoint)
    spec={'repo':str(REPO),'work':str(work),'attempt':str(attempt),'plan':plan(),'role':'run_a'}
    result=execute({**spec,'action':'evaluate'})
    argv=calls[-1]
    assert argv[2]=='experiments.run_evaluation'
    assert '--scientific' in argv and '--full' in argv
    assert argv[argv.index('--italian-target-count')+1]=='2000000'
    assert argv[argv.index('--output-dir')+1]==result['evaluation_dir']
    with patch('experiments.evaluate.evaluation.evaluate_italian_test') as test:
        execute({**spec,'action':'test'})
        assert test.call_args.args[3]==5_000_000
    result=execute({**spec,'action':'demo'})
    rows=read_json(result['generations_path'])
    assert len(rows)==9 and all(row['checkpoint_sha256']==sha256_file(checkpoint) for row in rows)
    assert all(row['decoding']=='greedy' for row in rows)
    execute({**spec,'action':'tokenizer'})
    assert calls[-1][2]=='experiments.evaluate.analysis.tokenizer_stats'
    execute({**spec,'action':'corpus'})
    assert calls[-1][2]=='experiments.prepare_datasets'
    assert calls[-1][calls[-1].index('--train-it-tokens')+1]=='1500000000'
    with pytest.raises(ValueError,match='Unknown job'):
        execute({**spec,'action':'unknown'})


def test_pilot_summary_reads_measured_monitor_save_and_evaluation(tmp_path,monkeypatch):
    work=tmp_path/'work';work.mkdir();attempt=work/'attempt';attempt.mkdir()
    run=work/'training/pilot';(run/'checkpoints').mkdir(parents=True)
    (run/'checkpoints/latest.pt').write_bytes(b'weights')
    logs={'execution':[{'event':'segment_start','segment_id':'s','start_targets':0},
                       {'event':'segment_end','segment_id':'s','elapsed_seconds':10}],
          'training':[{'event':'train','segment_id':'s','consumed_tokens':{'total':20},'loss':2,'elapsed_seconds':5},
                      {'event':'validation','segment_id':'s','monitor_seconds':3},
                      {'event':'checkpoint','segment_id':'s','consumed_tokens':{'total':20},'checkpoint_seconds':1,'recovery':True,'permanent':True}]}
    for name,rows in logs.items():(run/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    ledger=Ledger(work/'ledger.csv');row=ledger.start(mode='pilot',phase='eval_pilot')
    ledger.finish(row,'completed',12,allocated_gpu=True,decision='continue')
    monkeypatch.chdir(REPO)
    result=execute({'repo':str(REPO),'work':str(work),'attempt':str(attempt),'plan':plan(),'action':'pilot_summary'})
    report=read_json(result['pilot_summary'])
    assert report['monitor_seconds']==[3] and report['checkpoint_seconds'][0]['seconds']==1
    assert report['full_evaluation_seconds']==[12] and report['loop_targets_per_second']==2


def test_existing_evaluation_cli_forwards_new_arguments(tmp_path,monkeypatch):
    from experiments import run_evaluation
    output=tmp_path/'fresh'
    monkeypatch.setattr('sys.argv',['run_evaluation','--experiment-id','fixture','--checkpoint',str(tmp_path/'base.pt'),
        '--italian-data-dir',str(tmp_path/'it'),'--full','--scientific','--batch-size','8',
        '--italian-target-count','2000000','--output-dir',str(output)])
    with patch.object(run_evaluation,'evaluate_model') as evaluate:
        run_evaluation.main()
        assert evaluate.call_args.kwargs['scientific'] is True
        assert evaluate.call_args.kwargs['italian_target_count']==2_000_000
        assert evaluate.call_args.kwargs['output_dir']==output


def test_interrupted_command_stops_its_process_group(tmp_path):
    from experiments.track_f.ledger import run_command
    import signal
    child=type('Child',(),{'pid':12345})()
    child.wait=__import__('unittest.mock',fromlist=['Mock']).Mock(side_effect=[KeyboardInterrupt(),0])
    child.poll=lambda:None
    with patch('subprocess.Popen',return_value=child),patch('os.killpg') as terminate:
        with pytest.raises(KeyboardInterrupt):
            run_command(['inert'],tmp_path/'out.log',REPO)
        terminate.assert_called_once_with(12345,signal.SIGTERM)
