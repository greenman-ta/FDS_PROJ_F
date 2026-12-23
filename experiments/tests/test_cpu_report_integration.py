"""Tiny real CPU training through offline reporting, with explicitly synthetic scorers."""
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from validation_reference import sha256_file
from experiments.training import run as trainer
from experiments.evaluate.protocol import load_protocol
from experiments.evaluate.analysis.track_f_bundle import build_bundle
from experiments.track_f.ledger import Ledger, atomic_json

REPO = Path(__file__).resolve().parents[2]


def test_tiny_training_resume_to_report(tmp_path):
    torch.set_num_threads(1)
    repo=tmp_path/'repo';repo.mkdir();shutil.copytree(REPO/'templates',repo/'templates')
    work=repo/'runs/track_f';work.mkdir(parents=True)
    corpus=work/'corpus';protocol=load_protocol()
    model=MiniPLE(MiniPLEConfig(n_layers=1,d_model=8,d_ff=16,n_heads=2,n_kv_heads=1,head_dim=4,
                               ple_dim=2,attention_pattern='G',attn_backend='sdpa',loss_backend='chunked'))
    base=work/'base.pt';torch.save({'model':model.state_dict(),'model_config':asdict(model.cfg)},base)
    base_hash=sha256_file(base)
    protocol_path=work/'fixture_protocol.json';atomic_json(protocol_path,protocol)
    for language in ('it','en'):
        folder=corpus/language/'tokens';folder.mkdir(parents=True)
        tokenizer=folder/'tokenizer.json';shutil.copyfile(REPO/'baselines/validation/tokenizer.json',tokenizer)
        binary=folder/f'train_{language}.bin';(np.arange(2049)%31).astype(np.uint16).tofile(binary)
        atomic_json(folder/'metadata.json',{'dataset':{'name':'synthetic CPU fixture','revision':'fixture'},
            'packing':{'dtype':'uint16','extra_next_token_label':True},
            'tokenizer':{'local_file':'tokenizer.json','sha256':sha256_file(tokenizer)},
            'split_files':{'train':binary.name},'requested_tokens':{'train':2048},
            'file_sha256':{binary.name:sha256_file(binary)}})
        atomic_json(corpus/language/'screening.json',{'method':'synthetic_fixture_not_real_corpus','documents_checked':1})
    def monitor(model,**kwargs):
        return {lang:{'language':lang,'split':'dev' if lang=='it' else 'frozen','loss':1.5,'perplexity':math.exp(1.5),
                      'evaluated_targets':2_000_000 if lang=='it' else 262144,'data_sha256':lang+'_fixture',
                      'protocol_id':protocol['protocol_id'],'full_vocabulary':True,'dtype':'torch.float32','backend':'chunked'}
                for lang in ('it','en')}
    config=json.loads((REPO/'experiments/training/configs/cpt_it100.template.json').read_text())
    config.update(base_checkpoint=str(base),base_checkpoint_sha256=base_hash,inherited_training_tokens=49_999_872_000,
                  corpus_dir=str(corpus),english_data_dir=str(REPO/'baselines/validation'),evaluation_protocol=str(protocol_path),
                  device='cpu',dtype='fp32',attn_backend='sdpa',loss_backend='chunked',training_objective='full_vocabulary',
                  final_budget=64,micro_batch_size=1,max_update_targets=8,recovery_interval=16,monitoring_interval=16,
                  permanent_interval=32,warmup_targets=8,cooldown_targets=16,grad_clip=1.0)
    config['optimizer'].update(weight_decay=.1,beta1=.9,beta2=.95,muon_momentum=.95,muon_ns_steps=5)
    paths={'baseline':base}
    for role in ('run_a','run_b'):
        current={**config,'experiment_id':'exp_'+role,'include_english':role=='run_b'}
        directory=work/'training'/role
        if role=='run_b':
            original=trainer.handle_training_update
            def interrupted(update,**kwargs):
                original(update,**kwargs)
                if update['consumed_tokens']['total']==24:
                    raise InterruptedError('CPU fixture interruption')
            with patch.object(trainer,'handle_training_update',side_effect=interrupted):
                try:trainer.launch_fresh_run(current,directory,monitor=monitor)
                except InterruptedError:pass
            trainer.launch_resume_run(directory,monitor=monitor)
        else:
            trainer.launch_fresh_run(current,directory,monitor=monitor)
        registry=json.loads((directory/'checkpoints.json').read_text())
        paths[role]=directory/next(e['path'] for e in registry['checkpoints'] if e['is_final'])
    state={'phases':{},'work_root':str(work)}
    def phase(name,result):
        path=work/'attempts'/name/'result.json';atomic_json(path,result)
        state['phases'][name]={'status':'completed','result_path':str(path)}
    phase('corpus',{'corpus_dir':str(corpus)})
    for role,checkpoint in paths.items():
        directory=work/'attempts'/('eval_'+role)/'evaluation';digest=sha256_file(checkpoint)
        losses={lang:{'loss':1.5,'perplexity':math.exp(1.5),'validation_sha256':lang+'_fixture',
                      ('evaluated_targets' if lang=='it' else 'validation_tokens'):2_000_000 if lang=='it' else 262144,
                      'device':'cpu','dtype':'torch.float32','attention_backend':'sdpa','loss_backend':'chunked'} for lang in ('it','en')}
        execution={lang:{'split':'dev' if lang=='it' else 'frozen','data_sha256':lang+'_fixture',
                         'evaluated_targets':2_000_000 if lang=='it' else 262144,
                         **{key:losses[lang][key] for key in ('device','dtype','attention_backend','loss_backend')}} for lang in ('it','en')}
        report={'experiment_id':role,'run_id':'eval_'+role,'evaluation_kind':'scientific_full',
                'checkpoint':str(checkpoint),'checkpoint_sha256':digest,'tokenizer_sha256':'fixture_tokenizer',
                'protocol_id':protocol['protocol_id'],'loss':losses,'loss_execution':execution}
        for lang in ('it','en'):
            report[lang]={'results':{task['task']:{metric:.4 for metric in task['scoring']} for task in protocol['benchmark_tasks'][lang]},
                          'raw_results':{'n-samples':{task['task']:{'effective':2} for task in protocol['benchmark_tasks'][lang]}}}
        atomic_json(directory/'evaluation.json',report)
        atomic_json(directory/'run.json',{'status':'completed',**{k:report[k] for k in ('experiment_id','run_id','evaluation_kind','checkpoint_sha256')}})
        phase('eval_baseline' if role=='baseline' else f'eval_{role}_64',{'evaluation_dir':str(directory)})
        testdir=work/'attempts'/('test_'+role)/'evaluation'
        atomic_json(testdir/'italian_test_loss.json',{'loss':1.4,'perplexity':math.exp(1.4),'evaluated_targets':5_000_000,'checkpoint_sha256':digest})
        phase('test_'+role,{'evaluation_dir':str(testdir)})
    tok=work/'tokenizer';tok.mkdir()
    stats={'documents':2,'characters':100,'utf8_bytes':110,'tokens':30,'tokens_per_character':.3,
           'tokens_per_byte':30/110,'characters_per_token':100/30,'word_fertility':1.5,
           'fraction_documents_over_2048':0,'roundtrip_failures':0,'words':20,
           'document_length_tokens':dict(mean=15,median=15,p90=20,p99=22,max=23),
           'word_splits':dict(one_token=.6,two_tokens=.3,three_or_more_tokens=.1)}
    atomic_json(tok/'tokenizer_stats.json',{name:stats for name in ('it_dev','en_reference')})
    atomic_json(tok/'tokenizer_provenance.json',{name:{'source_role':name,'raw_path':'synthetic',
        'raw_sha256':'a'*64,'tokenizer_path':'synthetic','tokenizer_sha256':'b'*64,
        'sampling':{'method':'all_documents_in_saved_raw_split','document_limit':None}} for name in ('it_dev','en_reference')})
    phase('tokenizer',{'output_dir':str(tok)})
    demo=work/'demo.json';atomic_json(demo,[{'run_role':role,'prompt':'Synthetic prompt','continuations':['Synthetic output']} for role in paths])
    phase('demo',{'generations_path':str(demo)})
    atomic_json(work/'state.json',state)
    ledger=Ledger(work/'ledger.csv');row=ledger.start(mode='test',phase='synthetic_cpu',code_revision='fixture')
    ledger.finish(row,'completed',1,allocated_gpu=False,decision='continue')
    result=build_bundle(repo,work,{'benchmark_milestones':[32,64],'hypothesis':'synthetic integration fixture'})
    text=(result/'TECHNICAL_REPORT.md').read_text()
    assert 'Text answers' in text and 'Letters' in text
    assert '## Primary criterion' in text
    assert 'A succeeds: **no**' in text and 'Replay is useful: **no**' in text
    assert 'Candidate (A)' in text and 'Ablation (B)' in text
    assert 'development-set results' in text
    assert 'Study design: exploratory.' not in text
    draft=json.loads((result/'result.draft.json').read_text())
    assert draft['evaluation']['primary_criterion']['a_succeeds'] is False
    assert draft['parameters']['parameter_free_buffer_bytes']==10_485_760
    assert draft['environment']['package_versions_file']=='tables/environment.json'
    assert draft['environment']['compile_and_thread_settings']['run_a'][0]['compile'] is False
    policy=draft['timing']['compile_cache_policy']
    assert policy['per_training_run']['run_a'][0]['compile'] is False
    assert policy['per_training_run']['run_a'][0]['compile_mode'] is None
    assert policy['cache_state']=='not recorded'
    assert draft['timing']['segments_and_interruptions']['run_b']['downtime_seconds']>=0
    assert draft['correctness_checks']
    assert (result/'tables/faq_by_checkpoint.csv').exists()
    assert (result/'plots/training_objectives.png').exists()
    assert json.loads((result/'result.draft.json').read_text())['data']['replayed_tokens']['run_b']==8
    assert (result/'SHA256SUMS').exists()

    moved_repo=tmp_path/'relocated_repo'
    shutil.move(str(repo),moved_repo)
    rebuilt=build_bundle(moved_repo,moved_repo/'runs/track_f',{'benchmark_milestones':[32,64],'hypothesis':'synthetic integration fixture'})
    assert (rebuilt/'tables/faq_by_checkpoint.csv').exists()
