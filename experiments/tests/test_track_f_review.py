"""Synthetic checks for the prespecified Track F decision and report evidence."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.evaluate.analysis.track_f_bundle import (
    primary_criterion, segment_downtime, model_buffer_inventory, resource_rows,
    environment_fields, correctness_evidence, format_resource_table, format_primary_criterion,
)


def metrics(a_it=4, b_it=4.2, a_en=3.5, b_en=3.4):
    summary = {role: {'checkpoint_sha256': role, 'it': {'loss': 4.5}, 'en': {'loss': ce, 'evaluated_targets': 262144}}
               for role, ce in [('baseline', 3), ('run_a', a_en), ('run_b', b_en)]}
    test = {role: {'loss': ce, 'evaluated_targets': 5_000_000} for role, ce in [('baseline', 5), ('run_a', a_it), ('run_b', b_it)]}
    return summary, test


@pytest.mark.parametrize('a_it,b_it,a_en,b_en,a_success,replay', [
    (4,4.2,3.5,3.4,True,True),
    (5,5,3.5,3.5,False,False),
    (4,4.2,3.5,3.5,True,False),
    (4,5,3.5,3.4,True,False),
    (5.1,4.2,3.5,3.4,False,True),
])
def test_primary_criterion_success_failure_and_strict_ties(a_it,b_it,a_en,b_en,a_success,replay):
    summary, test = metrics(a_it,b_it,a_en,b_en)
    result = primary_criterion(summary,test)
    assert result['a_succeeds'] is a_success
    assert result['replay_useful'] is replay
    assert result['replay_hypothesis_rejected'] is (not replay)
    assert result['en_delta_from_original']['run_b'] == pytest.approx(b_en-3)
    assert 'preliminary' in format_primary_criterion(result)
    assert ('Replay is useful: **yes**' if replay else 'Replay is useful: **no**') in format_primary_criterion(result)


def test_criterion_rejects_nonfinite_values():
    summary,test=metrics();test['run_a']['loss']=float('nan')
    with pytest.raises(ValueError,match='finite'):
        primary_criterion(summary,test)


def segments():
    return [
        {'event':'segment_start','segment_id':'one','utc':'2026-12-13T10:00:00+00:00'},
        {'event':'segment_end','segment_id':'one','utc':'2026-12-13T10:00:20+00:00'},
        {'event':'segment_start','segment_id':'two','utc':'2026-12-13T10:00:35+00:00'},
        {'event':'segment_end','segment_id':'two','utc':'2026-12-13T10:01:00+00:00'},
    ]


def test_downtime_keeps_process_time_separate_and_missing_end_unknown():
    records=segments()
    result=segment_downtime(records)
    assert result['downtime_seconds']==15 and result['unknown_gaps']==0
    assert segment_downtime(records[:2])['downtime_seconds']==0
    assert segment_downtime([])['downtime_seconds']==0
    missing=segment_downtime([records[0],*records[2:]])
    assert missing['downtime_seconds'] is None and missing['unknown_gaps']==1
    bad=deepcopy(records);bad[2]['utc']='2026-12-13T10:00:10+00:00'
    assert segment_downtime(bad)['downtime_seconds'] is None


def test_template_table_uses_all_attempts_final_faq_and_replay():
    summary,test=metrics()
    evidence={role:{'consumed_targets':1_500_000_000,'replayed_targets':8,'peak_allocated_gib':10,
                    'peak_reserved_gib':12,'segment_records':segments()} for role in ('run_a','run_b')}
    ledger=[{'attempt_id':str(i),'phase':phase,'allocated_gpu_hours':hours,'wall_seconds':'12'}
            for i,(phase,hours) in enumerate([('train_run_a','1'),('eval_run_a_1500000000','.5'),
                ('test_run_a','.25'),('train_run_b',''),('eval_baseline','.2'),('corpus','100'),('train_pilot','50')])]
    faq=[{'checkpoint_sha256':role,'mean_all_six':value} for role,value in [('baseline',.2),('run_a',.4),('run_b',.5),('intermediate',.9)]]
    rows=resource_rows(summary,test,evidence,faq,ledger,primary_criterion(summary,test))
    assert rows[0]['gpu_hours']==.2
    assert rows[1]['gpu_hours']==1.75 and rows[1]['process_wall_seconds']==36
    assert rows[1]['consumed_tokens']==1_500_000_008
    assert rows[1]['logical_cpt_tokens']==1_500_000_000
    assert rows[1]['faq_mean_six']==.4 and rows[1]['target_reached'] is True
    assert rows[2]['gpu_hours'] is None and rows[2]['unknown_cost_attempts']==['3']
    text=format_resource_table(rows)
    assert all(label in text for label in ('Control (original)','Candidate (A)','Ablation (B)','IT test CE','n/a: Track F'))
    assert 'To be completed' not in text


def test_environment_template_fields_come_from_saved_records(tmp_path):
    env={'gpu':{'model':'3090','uuid':'GPU-example','driver':'550.54.15'},'cuda_version':'12.8','torch_version':'2.8.0',
         'cpu':'fixture CPU','cpu_count':8,'ram_bytes':123,'storage_path':'/work','storage_total_bytes':1000,
         'storage_free_bytes':900,'torch_threads':4,'torch_interop_threads':2,'packages':{'flash-attn':'2.8.3','liger-kernel':'0.8.4'}}
    evidence={'run_a':{'segment_records':[{'event':'segment_start','segment_id':'one','environment':env,
                                         'runtime':{'compile':True,'compile_mode':'max-autotune-no-cudagraphs','dtype':'bf16','master_dtype':'fp32'}}]}}
    result=environment_fields(evidence,{'run_a':{'dtype':'bf16'}},tmp_path)
    assert result['gpu_model_and_uuid']['run_a'][0]['uuid']=='GPU-example'
    assert result['driver_cuda_pytorch']['run_a'][0]['driver']=='550.54.15'
    assert result['cpu_ram_storage']['run_a'][0]['ram_bytes']==123
    assert result['compile_and_thread_settings']['run_a'][0]['compile'] is True
    assert result['compile_and_thread_settings']['run_a'][0]['compile_mode']=='max-autotune-no-cudagraphs'
    assert result['compile_and_thread_settings']['run_a'][0]['torch_threads']==4
    assert result['package_versions_file']=='tables/environment.json'
    assert json.loads((tmp_path/'environment.json').read_text())['run_a'][0]['environment']['packages']['liger-kernel']=='0.8.4'


def test_correctness_checks_do_not_invent_missing_evidence(tmp_path):
    missing=correctness_evidence([],tmp_path)
    assert all(check['status']=='not recorded' for check in missing)
    (tmp_path/'pilot_resume_verified.json').write_text(json.dumps({'segments':2,'replayed_targets':8}))
    checks=correctness_evidence([{'phase':'environment','status':'completed','attempt_id':'one','log_path':'stdout.log','command':'fake tests'}],tmp_path)
    assert checks[0]['status']=='completed' and checks[1]['status']=='passed'


def test_default_buffer_inventory_counts_every_layer_instance():
    result=model_buffer_inventory()
    assert result['buffer_instances']==25
    assert result['default_model_buffer_bytes']==10_485_760
    assert sum(item['bytes'] for item in result['buffers'])==10_485_760
    assert all(item['persistent'] is False for item in result['buffers'])
    assert sum(item['name'].endswith('.cos') for item in result['buffers'])==12


def test_primary_criterion_rejects_partial_reserved_test():
    summary,test=metrics();test['run_b']['evaluated_targets']=262144
    with pytest.raises(ValueError,match='5,000,000'):
        primary_criterion(summary,test)
