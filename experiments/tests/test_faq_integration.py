"""Check unchanged harness prompts and screening without downloading data."""
from pathlib import Path
import lm_eval
from lm_eval.tasks._yaml_loader import load_yaml
from experiments.evaluate.italian_benchmarks import load_task_configs, DATASET_REVISIONS
from experiments.evaluate.protocol import load_protocol
from experiments import data_screening


def test_original_six_prompts_and_protocol():
    configs=load_task_configs()
    faq=[config for config in configs if config['dataset_path']=='evalitahf/faq']
    assert len(configs)==10 and len(faq)==6
    original=Path(lm_eval.__file__).parent/'tasks/evalita_llm'
    for number,config in enumerate(faq,1):
        expected=load_yaml(original/f'_evalita-mp_faq_p{number}.yaml',resolve_func=True)
        for field in ('doc_to_text','doc_to_choice','test_split','metric_list'):
            assert config[field]==expected[field]
        assert config['dataset_kwargs']['revision']==DATASET_REVISIONS['evalitahf/faq']
    protocol=load_protocol()
    declared=[task for task in protocol['benchmark_tasks']['it'] if task['dataset']=='evalitahf/faq']
    assert len(declared)==6
    assert all(task['scoring']==['acc'] and task['split']=='test_1' for task in declared)


def test_screening_uses_original_rendered_faq_text(monkeypatch):
    doc={'question':'Quale risposta descrive correttamente il contenuto della domanda?',
         'A':' '.join(['alfa']*20),'B':' '.join(['beta']*20),'C':' '.join(['gamma']*20),
         'D':' '.join(['delta']*20),'correct_answer':'A'}
    seen=[]
    def dataset(path,name,**kwargs):
        seen.append(kwargs);return [doc]
    monkeypatch.setattr(data_screening,'load_dataset',dataset)
    configs=[c for c in load_task_configs() if c['dataset_path']=='evalitahf/faq']
    for config in configs:
        texts=list(data_screening._benchmark_items(config))
        assert len(texts)==5
        assert doc['question'] in texts[0]
        assert any(doc['A'] in text for text in texts)
    assert all(args['revision']==DATASET_REVISIONS['evalitahf/faq'] for args in seen)
