"""Independent guards for the handoff. No network, training, or production scores."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import c_run
import c_report
from plant_health.config import read_config, write_json
from plant_health.experiments.objectives import lock_variants
from plant_health.experiments.baselines import local_controls
from plant_health.paths import ROOT


def synthetic_decision(scores, choice):
    return dict(seed=0,purpose='production',status='selected',test_data_used=False,
                criterion='validation_flat_macro_f1',disease_weight=choice,
                candidates=[dict(weight=w,validation_flat_macro_f1=s)
                            for w,s in zip((.25,.5,1.,2.),scores)])


class GuardTests(unittest.TestCase):
    def test_validates_top_level_not_reference(self):
        d=synthetic_decision((.3,.4,.4,.55),2.)
        d['reference']={'config':{'loss':{'disease_weight':.25}}}
        self.assertEqual(c_run.winner(d)['weight'],2.)
        d['disease_weight']=.25
        with self.assertRaises(ValueError):
            c_run.winner(d)

    def test_validation_only_and_four_candidates(self):
        d=synthetic_decision((.1,.4,.4,.4),1.)
        self.assertEqual(c_run.winner(d)['weight'],1.)
        with self.assertRaises(ValueError):
            c_run.winner(dict(d,test_data_used=True))
        with self.assertRaises(ValueError):
            c_run.winner(dict(d,candidates=d['candidates'][:-1]))

    def test_upstream_plan_accepted_but_sampler_drift_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            cfg=read_config(ROOT/'configs/disease.yaml','full',['train.workers=0'])
            cfg['model'].update(num_species=1081)
            cfg['model']['backbone']['initial_weights']='weights/dinov2_vits14.pth'
            d=synthetic_decision((.12,.2,.4,.7),2.)
            d['reference']={'config':cfg}
            write_json(root/'decision.json',d)
            import os
            cwd=Path.cwd()
            try:
                os.chdir(ROOT)
                lock_variants(root/'decision.json',root/'plan','runs')
                local_controls(root/'plan')
                with patch.object(c_run,'PLAN',root/'plan'):
                    for name,s in c_run.ORDER:
                        self.assertEqual(c_run.locked(name,s,2.)['model']['fusion'],c_run.FUSIONS[name])
                    y=root/'plan/mean_local_seed1.yaml'
                    y.write_text(y.read_text().replace('host_balanced','random'))
                    with self.assertRaises(ValueError):
                        c_run.locked('mean_local',1,2.)
            finally:
                os.chdir(cwd)

    def test_chosen_run_never_retrained(self):
        with tempfile.TemporaryDirectory() as td:
            import os
            cwd=Path.cwd()
            try:
                os.chdir(td)
                with patch.object(c_run,'train') as trainer:
                    with self.assertRaisesRegex(ValueError,'Cannot train Full seed0'):
                        c_run.run_one('full',0,{},None)
                    trainer.assert_not_called()
            finally:
                os.chdir(cwd)

    def test_report_rejects_missing_or_stale_occlusion(self):
        import os
        cwd=Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                with patch.object(c_run, 'occlusion') as infer:
                    with self.assertRaisesRegex(ValueError, 'Missing occlusion'):
                        c_run.run_occlusion(0, read_only=True)
                    write_json('results/occlusion/seed0/c_checkpoint.json', {'sha256':'stale'})
                    write_json('runs/full_seed0/best.pt', {})
                    with self.assertRaisesRegex(ValueError, 'mismatched'):
                        c_run.run_occlusion(0, read_only=True)
                    infer.assert_not_called()
            finally:
                os.chdir(cwd)

    def test_demo_never_packaged_as_real(self):
        with self.assertRaises(ValueError):
            c_report.write(Path('unused'),[dict(demo=True)]*9,[],{})

    def test_full_archive_has_complete_verifiable_manifest_without_weight(self):
        import hashlib
        import os
        import zipfile
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                tag = 'full_seed1'
                model = Path('runs')/tag/'best.pt'
                pred = Path('runs/eval')/tag/'plantwild'
                files = [model, pred/'logits.pt', pred/'c_checkpoint.json']
                for p in [*files, c_run.DECISION, c_run.OUT/'lock.json']:
                    write_json(p, {'test':True})
                receipt = c_run.write_handoff(tag, files)
                archive = receipt.with_suffix('.zip')
                with zipfile.ZipFile(archive) as z:
                    lines = z.read(str(receipt)).decode().splitlines()
                    index = {name:h for h,name in (line.split('  ',1) for line in lines)}
                    self.assertEqual(set(index),set(z.namelist())-{str(receipt)})
                    self.assertNotIn(str(model), z.namelist())
                    self.assertIn(str(c_run.DECISION),index)
                    self.assertIn(str(c_run.OUT/'lock.json'),index)
                    self.assertIn(str(pred/'c_checkpoint.json'),index)
                    for name,h in index.items():
                        self.assertEqual(h, hashlib.sha256(z.read(name)).hexdigest())
                self.assertEqual(archive.with_suffix('.zip.sha256').read_text(),
                                 f'{c_run.digest(archive)}  {archive.name}\n')
            finally:
                os.chdir(cwd)


if __name__=='__main__':
    unittest.main()
