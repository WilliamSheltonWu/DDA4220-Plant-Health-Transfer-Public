"""Run only the nine locked C evaluations. Never train Full seed 0.

Invoke from the official checkout. This uses the upstream trainer, calibration,
evaluation, and occlusion procedures. Each stage can be run independently.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import torch
from plant_health.config import read_config, write_json
from plant_health.evaluation.evaluate import evaluate
from plant_health.evaluation.occlusion import occlusion
from plant_health.training.train import train
from plant_health.paths import ROOT

from c_audit import (BASE, BASE_SHA, COMMIT, DECISION, FUSIONS, MANIFEST, TAXONOMY,
                     WEIGHTS, check_data, digest, read, require)

ORDER = [('full',s) for s in range(3)] + [(m,s) for s in range(3)
                                        for m in ('global_only','mean_local')]
RECORDS = ('config.json','environment.json','history.csv','history.jsonl',
           'provenance.json','summary.json','calibration.json','training_cost.json')
EVAL = ('metrics.json','predictions.csv','logits.pt','per_class.csv','c_checkpoint.json')
OUT = Path('results/task_c')
PLAN = Path('plans/final')


def winner(d):
    require(d.get('status')=='selected' and d.get('seed')==0 and
            d.get('purpose')=='production' and d.get('criterion')=='validation_flat_macro_f1'
            and d.get('test_data_used') is False, 'Expected D validation-only selection')
    candidates = d['candidates']
    require(sorted(c['weight'] for c in candidates)==[.25,.5,1.,2.], 'Four distinct weights required')
    require(all(0 <= c['validation_flat_macro_f1'] <= 1 for c in candidates), 'Invalid scores')
    best = max(candidates,key=lambda c:(c['validation_flat_macro_f1'],
                                       -abs(c['weight']-1),-c['weight']))
    require(best['weight']==d['disease_weight'], 'Selected weight disagrees with validation scores')
    return best


def canonical(config):
    # The trainer resolves these fields from the base and may store a search-specific run root.
    from copy import deepcopy
    cfg = deepcopy(config)
    cfg.pop('lambda_decision',None)
    cfg.pop('run_root',None)
    cfg['model'].pop('num_species',None)
    cfg['model']['backbone'].pop('initial_weights',None)
    return cfg


def locked(name, seed, weight):
    path = PLAN / f'{name}_seed{seed}.yaml'
    cfg = read_config(path)
    reference = read_config('configs/disease.yaml',name,['train.workers=0'])
    reference['seed'] = seed
    reference['loss']['disease_weight'] = weight
    require(canonical(cfg)==canonical(reference) and cfg['run_root']=='runs',
            f'{path}: settings differ from the C protocol')
    require(cfg['model']['fusion']==FUSIONS[name] and cfg['init_species']==str(BASE),
            f'{path}: wrong model or species base')
    return cfg


def validate_selected(run, cfg, selected=None, expected_sha=None):
    for item in ('best.pt', *RECORDS):
        require((run/item).is_file(),f'Missing {run/item}')
    sha = digest(run/'best.pt')
    if expected_sha:
        require(sha == expected_sha.lower(), 'Full seed0 SHA-256 differs from the supplied winner')
    ckpt = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    summary, cal = read(run/'summary.json'), read(run/'calibration.json')
    require(ckpt['kind']=='selected_model' and ckpt['selection_metric']=='flat_macro_f1',
            'Expected selected validation model')
    require(canonical(ckpt['config'])==canonical(cfg)==canonical(read(run/'config.json')),
            f'{run}: checkpoint does not match its locked configuration')
    require(ckpt['taxonomy']==read(TAXONOMY)['classes'], 'Taxonomy mismatch')
    prov = ckpt['provenance']
    require(prov['n_train']==12407 and prov['n_val']==1725 and prov['manifest']==str(MANIFEST)
            and prov['species_base']==str(BASE) and prov['data_release_id']==read('data/metadata/data_release.json')['release_id'],
            f'{run}: unrecognized base or split')
    score = ckpt['selection_score']
    require(summary['epochs_completed']==20 and 1<=ckpt['epoch']==summary['best_epoch']<=20
            and score==summary['best_metrics']['flat_macro_f1']==summary['best_score']
            and 0<=score<=1 and (selected is None or score==selected['validation_flat_macro_f1']),
            f'{run}: inconsistent best epoch/validation result')
    require(cal['split']=='val' and cal['rule']=='validation_binary_macro_f1' and
            cal['threshold']==ckpt['threshold'] and math.isfinite(ckpt['threshold']),
            f'{run}: incomplete validation calibration')
    with (run/'history.csv').open(encoding='utf-8-sig') as f:
        history=list(csv.DictReader(f))
    require([int(x['epoch']) for x in history]==list(range(1,21)) and
            all(math.isfinite(float(x['train_loss'])) and math.isfinite(float(x['val_macro_f1']))
                for x in history), f'{run}: invalid training history')
    return sha


def restore(path, config, selected, actual_sha):
    # Paths in D's decision can point to another machine. Copy only from an explicit folder.
    src = Path(path).resolve()
    dest = WEIGHTS.parent
    validate_selected(src,config,selected,actual_sha)
    if src!=dest.resolve():
        require(not dest.exists(),f'Preserving existing {dest}. Verify it before reuse.')
        require(not any(p.is_symlink() for p in src.rglob('*')), 'Unexpected link in winner folder')
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as wd:
            temp = Path(wd)/dest.name
            shutil.copytree(src,temp)
            validate_selected(temp,config,selected,actual_sha)
            temp.rename(dest)


def check_lock(sha, restore_from=None):
    require(DECISION.is_file(),f'Waiting for D: {DECISION}, plans/final YAMLs and the winning run')
    selected = winner(read(DECISION))
    require(sha and len(sha)==64, 'Use --winner-sha256 with the checksum supplied by D')
    require(digest(BASE)==BASE_SHA,'Incorrect species base')
    configs = {(m,s):locked(m,s,selected['weight']) for m,s in ORDER}
    if restore_from:
        restore(restore_from,configs['full',0],selected,sha)
    got = validate_selected(WEIGHTS.parent,configs['full',0],selected,sha)
    trace = dict(selected_candidate=selected, winner_sha256=got, species_base_sha256=BASE_SHA,
                 release_manifest_sha256=digest(MANIFEST), decision_sha256=digest(DECISION),
                 code_commit=COMMIT, config_sha256={f'{m}_seed{s}':digest(PLAN/f'{m}_seed{s}.yaml')
                                                     for m,s in ORDER})
    receipt=OUT/'lock.json'
    if receipt.exists():
        require(read(receipt)==trace,'Changed lock, use a fresh workspace')
    else:
        write_json(receipt,trace)
    return configs


def write_handoff(tag, files):
    receipt=OUT/'handoffs'/f'{tag}.SHA256SUMS'
    receipt.parent.mkdir(parents=True,exist_ok=True)
    full=tag.startswith('full_seed')
    if full:
        files=[p for p in files if p!=Path('runs')/tag/'best.pt']
        files.extend([OUT/'lock.json', DECISION])
    receipt.write_text(''.join(f'{digest(p)}  {p}\n' for p in files))
    if full:
        archive=receipt.with_suffix('.zip')
        with tempfile.TemporaryDirectory(dir=receipt.parent) as temp:
            candidate=Path(temp)/archive.name
            with zipfile.ZipFile(candidate,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for f in [*files,receipt]:
                    z.write(f,str(f))
            with zipfile.ZipFile(candidate) as z:
                require(z.testzip() is None,'Bad Full handoff ZIP')
            candidate.replace(archive)
        archive.with_suffix('.zip.sha256').write_text(f'{digest(archive)}  {archive.name}\n')
    return receipt


def run_one(name, seed, cfg, args):
    tag = f'{name}_seed{seed}'
    run = Path('runs')/tag
    if not (run/'summary.json').exists():
        require((name,seed)!=('full',0), 'Cannot train Full seed0')
        require(args.stage in ('all','full','controls'),f'Incomplete run: {run}')
        if run.exists():
            last = run/'last.pt'
            require(args.resume and last.is_file(),f'Existing partial run {run}. Inspect before --resume.')
            state=torch.load(last,map_location='cpu',weights_only=True)
            require(canonical(state['config'])==canonical(cfg) and state['config']['run_root']=='runs',
                    f'{last}: different plan')
            saved=state['config']
            del state
            train(saved,resume=last)
        else:
            train(cfg)
    sha=validate_selected(run,cfg,expected_sha=args.winner_sha256 if tag=='full_seed0' else None)
    folder=Path('runs/eval')/tag/'plantwild'
    if not folder.exists():
        require(args.stage in ('all','full','controls'), f'Missing evaluation {folder}')
        evaluate(run/'best.pt',MANIFEST,'data/raw',split='test',output=folder,device='cuda')
        write_json(folder/'c_checkpoint.json',{'sha256':sha})
    require((folder/'c_checkpoint.json').is_file() and read(folder/'c_checkpoint.json')['sha256']==sha,
            f'Unverified existing evaluation, preserving {folder}')
    import c_ablation
    from plant_health.datasets.manifest import Taxonomy,read_manifest
    c_ablation._read_run(ROOT,name,seed,False,read_manifest(MANIFEST,'test'),
                         Taxonomy.load(TAXONOMY),read('data/metadata/data_release.json')['release_id'])
    files=[run/p for p in (*RECORDS,'best.pt')]+[folder/p for p in EVAL]+[PLAN/f'{tag}.yaml']
    receipt=write_handoff(tag,files)
    print(f'{tag} validated on 3519 examples. Local handoff: {receipt}',flush=True)


def run_occlusion(seed, read_only=False):
    folder=Path('results/occlusion')/f'seed{seed}'
    ckpt=Path('runs')/f'full_seed{seed}'/'best.pt'
    receipt=folder/'c_checkpoint.json'
    if not folder.exists():
        require(not read_only, f'Missing occlusion {folder}')
        occlusion(ckpt,MANIFEST,'data/raw',folder,device='cuda',max_images=100,
                  fraction=.1,random_repeats=10,seed=0)
        write_json(receipt,{'sha256':digest(ckpt)})
    require(receipt.is_file() and read(receipt)['sha256']==digest(ckpt),
            f'Preserving {folder}: missing/mismatched checkpoint receipt')
    import c_occlusion
    c_occlusion._load(ROOT,seed,False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','full','controls','occlusion','report','all'])
    parser.add_argument('--winner-sha256',help='SHA-256 of best.pt supplied by D')
    parser.add_argument('--restore-from',type=Path,help='Optional full_seed0 directory from D')
    parser.add_argument('--resume',action='store_true',help='Resume compatible last.pt only')
    args=parser.parse_args()
    if args.restore_from:
        args.restore_from=args.restore_from.resolve()
    os.chdir(ROOT)
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    require(head==COMMIT, 'Use the team code revision')
    require(not subprocess.call(['git','diff','--quiet','HEAD','--','src','configs']),
            'Check unexpected changes to model code or configuration')
    audit=check_data(OUT/'evidence',args.stage not in ('report','check') and DECISION.is_file() and torch.cuda.is_available())
    print(json_report(audit),flush=True)
    configs=check_lock(args.winner_sha256,args.restore_from)
    if args.stage=='check':
        print('Winner, full schedule and input checksums verified.')
        return
    if args.stage!='report':
        require(torch.cuda.is_available(),'Run on the assigned CUDA node')
    for name,seed in (ORDER[:3] if args.stage in ('full','occlusion') else ORDER):
        run_one(name,seed,configs[name,seed],args)
    if args.stage in ('all','occlusion','report'):
        for seed in range(3):
            run_occlusion(seed, read_only=args.stage=='report')
    if args.stage in ('all','report'):
        import c_ablation, c_occlusion, c_report
        rows,pairs=c_ablation.analyze(ROOT,OUT)
        occ=c_occlusion.analyze(ROOT,OUT)
        c_report.write(OUT,rows,pairs,occ)


def json_report(audit):
    return f"CUDA {audit['cuda_available']} | {audit['release']} | missing: {', '.join(audit['missing_inputs']) or 'none'}"


if __name__=='__main__':
    try:
        main()
    except (FileNotFoundError,ValueError) as e:
        raise SystemExit(str(e))
