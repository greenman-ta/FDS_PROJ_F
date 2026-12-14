"""CPU checks for CPT runtime records, configuration and numerical path."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from experiments.training import run
from experiments.training.runtime import memory_peaks, environment_record
from types import SimpleNamespace

class RuntimeTest(unittest.TestCase):
    def test_cpu_segments_completed_and_interrupted(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)
            with run.execution_segment(directory, {'run_id':'fixture'}, torch.device('cpu'), 0):
                pass
            with self.assertRaises(InterruptedError):
                with run.execution_segment(directory, {'run_id':'fixture'}, torch.device('cpu'), 8):
                    raise InterruptedError('fixture')
            rows=[json.loads(line) for line in (directory/'execution.jsonl').read_text().splitlines()]
            self.assertEqual([r['status'] for r in rows if r['event']=='segment_end'], ['completed','interrupted'])
            self.assertIn('environment', rows[0])
            self.assertIsNone(rows[0]['peak_allocated_gib'])
            self.assertTrue(all('utc' in row for row in rows))

    def test_gpu_uuid_prefix_matches_driver(self):
        uuid = "1234abcd-0000-0000-0000-000000000000"
        properties = SimpleNamespace(name="NVIDIA GeForce RTX 3090", uuid=uuid)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(torch.cuda, 'get_device_properties', return_value=properties), patch(
                'experiments.training.runtime.subprocess.check_output',
                return_value=f"GPU-{uuid}, 550.54.15\n",
            ):
                result = environment_record(torch.device('cuda'), folder)
        self.assertEqual(result['gpu']['driver'], '550.54.15')
        self.assertEqual(result['gpu']['uuid'], 'GPU-' + uuid)

    def test_memory_units_with_mock_cuda(self):
        with patch.object(torch.cuda,'max_memory_allocated',return_value=2**31), patch.object(torch.cuda,'max_memory_reserved',return_value=3*2**30):
            self.assertEqual(memory_peaks(torch.device('cuda')), {'peak_allocated_gib':2.0,'peak_reserved_gib':3.0})

    def test_cpu_fp32_update_reuses_autocast_and_changes_weights(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.linear=torch.nn.Linear(2,1)
            def forward(self,x,y):
                return (self.linear(x)-y).square().mean()
        model=Tiny(); optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        before=model.linear.weight.detach().clone()
        with patch.object(run,'autocast_context',wraps=run.autocast_context) as context:
            loss, count=run.train_update(model,optimizer,[(torch.ones(2,2),torch.zeros(2,1))],grad_clip=1.0,device=torch.device('cpu'),dtype=torch.float32)
        context.assert_called_once_with(torch.device('cpu'),torch.float32)
        self.assertEqual(count,2);self.assertGreaterEqual(loss,0)
        self.assertFalse(torch.equal(before,model.linear.weight))

    def test_schedule_and_actual_lr_groups(self):
        optimizer=type('Optimizer',(),{'param_groups':[{'kind':'adamw','lr':.0006},{'kind':'muon','lr':.0008}]})()
        def update(model,optimizer,loaders,plan,**kwargs):
            return 1.0,{'total':sum(plan.values()),**plan}
        with patch.object(run,'run_planned_update',side_effect=update):
            rows=list(run.iter_training_updates(None,optimizer,{},final_budget=16,max_update_targets=4,include_english=False,
                grad_clip=1,recovery_interval=4,monitoring_interval=8,permanent_interval=16,
                initial_counts={'total':0,'it':0,'en':0},completed_steps=0,warmup_targets=4,cooldown_targets=4))
        self.assertAlmostEqual(rows[0]['lr_by_group']['adamw'],.0006/4)
        self.assertAlmostEqual(rows[1]['lr_by_group']['muon'],.0008)
        self.assertEqual(rows[-1]['consumed_tokens']['total'],16)
        with self.assertRaises(ValueError):
            run.learning_rate_multiplier(0,16,warmup_targets=12,cooldown_targets=8)

    def test_template_nulls_rejected_before_io(self):
        path=Path(run.__file__).parent/'configs/cpt_it100.template.json'
        with self.assertRaises(ValueError):
            run.load_training_config(path)

if __name__=='__main__':
    unittest.main()
