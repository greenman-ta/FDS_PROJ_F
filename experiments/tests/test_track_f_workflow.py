"""Exercise orchestration decisions with inert commands and temporary evidence."""

import csv
import json
from pathlib import Path

import pytest

from experiments.run_track_f import phase_plan, validate_plan
from experiments.track_f.ledger import Ledger, Workflow, atomic_json
from experiments.evaluate.analysis.faq_summary import summarize_faq
from experiments.evaluate.analysis.training_evidence import training_evidence

REPO = Path(__file__).resolve().parents[2]


def plan():
    value = json.loads((REPO / 'experiments/track_f/plan.template.json').read_text())
    value.update(warmup_targets=5_000_000, cooldown_targets=450_000_000,
                 training_objective='full_vocabulary', pilot_targets=50_000_000,
                 pilot_approved=True, benchmark_milestones=[150_000_000, 1_500_000_000])
    return value


def test_order_and_explicit_decisions():
    value = plan(); validate_plan(value, 'full')
    phases = [item[0] for item in phase_plan('full', value)]
    assert phases.index('eval_run_a_1500000000') < phases.index('train_run_b')
    assert phases.index('eval_run_b_1500000000') < phases.index('test_baseline')
    assert phases[-3:] == ['demo', 'report', 'package']
    value['pilot_approved'] = False
    with pytest.raises(ValueError, match='Review pilot'):
        validate_plan(value, 'full')


def test_completed_phase_is_not_repeated(tmp_path):
    calls = []
    def executor(command, log, cwd):
        calls.append(command)
        atomic_json(log.parent / 'result.json', {'ok': True})
        return 0
    workflow = Workflow(tmp_path, REPO, 'prepare', plan(), executor=executor, allocated_gpu=False)
    make = lambda attempt: ['inert-command']
    assert workflow.phase('corpus', make) == {'ok': True}
    again = Workflow(tmp_path, REPO, 'prepare', plan(), executor=executor, allocated_gpu=False)
    assert again.phase('corpus', make) == {'ok': True}
    assert len(calls) == 1
    assert again.ledger.rows[0]['status'] == 'completed'


@pytest.mark.parametrize('successful_last', [True, False])
def test_three_training_resume_attempts(tmp_path, successful_last):
    run = tmp_path / 'training'; calls = []
    def executor(command, log, cwd):
        calls.append(command)
        (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (run / 'checkpoints/latest.pt').touch()
        if successful_last and len(calls) == 4:
            atomic_json(log.parent / 'result.json', {'consumed_targets': 64})
            return 0
        return 1
    workflow = Workflow(tmp_path, REPO, 'pilot', plan(), executor=executor)
    make = lambda attempt: ['resume' if run.exists() else 'fresh']
    if successful_last:
        workflow.phase('training', make, training_dir=run, attempts=4)
    else:
        with pytest.raises(Exception):
            workflow.phase('training', make, training_dir=run, attempts=4)
    assert calls == [['fresh'], ['resume'], ['resume'], ['resume']]
    assert [r['status'] for r in workflow.ledger.rows][:3] == ['failed'] * 3
    assert workflow.ledger.rows[-1]['status'] == ('completed' if successful_last else 'failed')


def test_nontraining_errors_stop_and_open_attempt_is_unknown(tmp_path):
    workflow = Workflow(tmp_path, REPO, 'prepare', plan(), executor=lambda *args: 1)
    with pytest.raises(Exception):
        workflow.phase('evaluation', lambda attempt: ['fake'])
    assert len(workflow.ledger.rows) == 1
    workflow.ledger.start(mode='prepare', phase='killed')
    recovered = Ledger(tmp_path / 'ledger.csv')
    assert recovered.rows[-1]['status'] == 'interrupted'
    assert recovered.rows[-1]['wall_seconds'] == ''
    assert recovered.rows[-1]['allocated_gpu_hours'] == ''


def test_interruption_preserves_attempt(tmp_path):
    def interrupted(*args):
        raise KeyboardInterrupt()
    workflow = Workflow(tmp_path, REPO, 'pilot', plan(), executor=interrupted)
    with pytest.raises(KeyboardInterrupt):
        workflow.phase('training', lambda attempt: ['fake'], training_dir=tmp_path / 'train', attempts=4)
    assert len(workflow.ledger.rows) == 1
    assert workflow.ledger.rows[0]['status'] == 'interrupted'


def test_faq_means_keep_formats_and_checkpoints_separate(tmp_path):
    scores = [.2, .4, .1, .3, .8, 1.0]
    rows = [{'language':'it','task':f'evalita-mp_faq_prompt-{i}', 'metric':'acc',
             'experiment_id':'A','checkpoint_sha256':digest,'n_examples':401,
             'cpt_tokens_total':position,'protocol_id':'faq','value':value}
            for digest, position in [('a'*64,150_000_000),('b'*64,300_000_000)]
            for i,value in enumerate(scores,1)]
    result = summarize_faq(rows, tmp_path / 'faq.csv')
    assert len(result) == 2
    assert result[0]['mean_all_six'] == pytest.approx(sum(scores) / 6)
    assert result[0]['mean_text_answers_1_2_5_6'] == pytest.approx(.6)
    assert result[0]['mean_letters_3_4'] == pytest.approx(.2)
    with pytest.raises(ValueError, match='all six'):
        summarize_faq(rows[:-1], tmp_path / 'incomplete.csv')
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_faq(rows + [rows[0]], tmp_path / 'duplicate.csv')


def test_replay_uses_segment_deltas_not_cumulative_counts(tmp_path):
    execution=[{'event':'segment_start','segment_id':'first','start_targets':0},
               {'event':'segment_end','segment_id':'first','elapsed_seconds':2},
               {'event':'segment_start','segment_id':'resume','start_targets':8}]
    training=[{'event':event,'segment_id':segment,'consumed_tokens':{'total':total},
               'loss':1.0,'elapsed_seconds':1.0}
              for event,segment,total in [('train','first',8),('train','first',12),
                                          ('train_replay','resume',12),('train','resume',16)]]
    for name,records in [('execution',execution),('training',training)]:
        (tmp_path / f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    report=training_evidence(tmp_path)
    assert report['replayed_targets']==4
    assert report['replayed_updates']==1
    assert report['consumed_targets']==16
    assert report['open_segments']==['resume']
    assert report['peak_allocated_gib'] is None
