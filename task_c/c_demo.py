"""Rehearse the entire analysis in a new, isolated synthetic folder on CPU."""
import argparse
import os
from pathlib import Path
from plant_health.config import read_config, write_json
from plant_health.paths import ROOT
from plant_health.experiments.bootstrap import bootstrap
from plant_health.training.train import train
from plant_health.evaluation.evaluate import evaluate
from plant_health.evaluation.occlusion import occlusion
import c_ablation
import c_occlusion


def run(folder):
    folder = folder.resolve()
    os.chdir(ROOT)
    folder.mkdir(parents=True, exist_ok=False)
    bootstrap(folder)
    for method in ('full', 'global_only', 'mean_local'):
        for seed in range(3):
            config = read_config(folder / 'configs' / f'{method}.yaml')
            config['seed'] = seed
            assert config['protocol']['purpose'] == 'fixture'
            run = train(config)
            checkpoint = run / 'best.pt'
            data = config['data']
            evaluate(checkpoint, data['manifest'], data['root'], device='cpu',
                     output=folder / 'runs/eval' / run.name / 'plantwild')
            if method == 'full':
                occlusion(checkpoint, data['manifest'], data['root'],
                          folder / f'results/occlusion/seed{seed}', device='cpu',
                          max_images=100, fraction=0.1, random_repeats=10, seed=0)
    outputs = folder / 'demo_only'
    rows, pairs = c_ablation.analyze(folder, outputs, demo=True)
    cases = c_occlusion.analyze(folder, outputs, demo=True)
    status = dict(purpose='synthetic integration test only', independent_test_images=4,
                  formal_plantwild_results=False, evals=len(rows), paired_statistics=len(pairs),
                  full_models=3, records=len(cases['records']), displayed_cases=len(cases['cases']))
    write_json(outputs / 'verification.json', status)
    print(status)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('new_directory', type=Path)
    run(cli.parse_args().new_directory)
