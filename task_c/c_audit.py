"""Check the normal split and freeze C's prediction-independent case list."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import torch
from plant_health.config import write_json, environment
from plant_health.datasets.manifest import Taxonomy, read_manifest
from plant_health.evaluation.occlusion import select_case_indices
from plant_health.paths import ROOT

MANIFEST = Path('data/manifests/plantwild.csv')
TAXONOMY = Path('data/metadata/plantwild_taxonomy.json')
BASE = Path('runs/species_dino_seed0/species_base.pt')
BASE_SHA = 'b35ac9e54e1ad5cdfd41c093f0e16836c040ec1a146d415383683bddb61b2688'
DECISION = Path('decisions/lambda.json')
WEIGHTS = Path('runs/full_seed0/best.pt')
FUSIONS = {'full':'guided', 'global_only':'global', 'mean_local':'mean'}
EXPECTED = {MANIFEST:'6746335c8cc34a82755e087c305bf4479c3d2613373d6e23a770678973e480ba',
            TAXONOMY:'a5f32088769a4cde88f730f2741a3780003bb6af76918f5199d28845cd0be2a9'}
SPLITS = {'train':12407, 'val':1725, 'test':3519}
COMMIT = '77894da9dfa475014827d0382c8857bc991ff5dd'


def require(condition, msg):
    if not condition:
        raise ValueError(str(msg))


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_image(row):
    with Image.open(Path('data/raw') / row['path']) as im:
        im.convert('RGB').load()
    return row['split']


def check_data(out, decode_images=False):
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    os.chdir(ROOT)
    for path, expected in EXPECTED.items():
        require(digest(path) == expected, f'Unexpected release file {path}')
    rows = read_manifest(MANIFEST)
    t = Taxonomy.load(TAXONOMY)
    require((len(t.classes),len(t.healthy),len(t.diseased)) == (89,30,59), 'Wrong class partition')
    require(Counter(r['split'] for r in rows)==SPLITS, 'Wrong split sizes')
    for key in ('image_id','path'):
        require(len({r[key] for r in rows})==len(rows), f'Duplicate {key}')
    require(all(r['dataset']=='plantwild' and r['health']==t.state(r['class_id']) and
                r['label_quality']=='verified' and r['host']==t.host(r['class_id']) for r in rows),
            'Unexpected host, health, dataset or quality')
    test = [r for r in rows if r['split']=='test']
    indices = select_case_indices(test,100,0)
    cases = [test[i] for i in indices]
    require(len(set(indices))==100, 'Expected 100 distinct test examples')
    with (out/'fixed_cases.csv').open('w',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['order','test_index','image_id','path','class_id','class_name','truth_coarse','health','host'])
        for j,(i,r) in enumerate(zip(indices,cases)):
            k = r['class_id']
            w.writerow([j,i,r['image_id'],r['path'],k,t.classes[k]['name'],t.coarse(k),r['health'],r['host']])
    def stats(group):
        return dict(n=len(group), healthy=sum(r['health']==0 for r in group),
                    diseased=sum(r['health']==1 for r in group), hosts=len({r['host'] for r in group}),
                    raw_classes=len({r['class_id'] for r in group}),
                    coarse_classes=len({t.coarse(r['class_id']) for r in group}))
    verified = None
    if decode_images:
        with ThreadPoolExecutor(4) as pool:
            verified = dict(Counter(pool.map(check_image,rows)))
        require(verified == SPLITS, 'Some images missing or unreadable')
    need = [BASE,DECISION,WEIGHTS,WEIGHTS.with_name('calibration.json'),WEIGHTS.with_name('summary.json')]
    need.extend(Path(f'plans/final/{name}_seed{s}.yaml') for name in FUSIONS for s in range(3))
    base_sha = digest(BASE) if BASE.is_file() else None
    if base_sha:
        require(base_sha == BASE_SHA, "Unexpected species base")
        report = read(BASE.with_name("merge_report.json"))
        errors = {k:max(report[k].values()) for k in ("merge_max_abs","reload_max_abs")}
        require(all(0<=x<=1e-4 for x in errors.values()), "Base check failed")
    audit = dict(species_base_sha256=base_sha, species_checks=errors if base_sha else None,commit=COMMIT, release=read('data/metadata/data_release.json')['release_id'],
                 file_sha256={str(p):digest(p) for p in [MANIFEST,TAXONOMY]},
                 fixed_cases_sha256=digest(out/'fixed_cases.csv'),unique_ids_and_paths=True,
                 splits={k:stats([r for r in rows if r['split']==k]) for k in SPLITS},
                 images_decoded=verified, fixed_cases=stats(cases), selection_seed=0,
                 environment=environment('cuda' if torch.cuda.is_available() else 'cpu'),
                 mps_available=torch.backends.mps.is_available(), cuda_available=torch.cuda.is_available(),
                 missing_inputs=[str(p) for p in need if not p.is_file()])
    write_json(out/'audit.json',audit)
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--decode-images',action='store_true')
    args=parser.parse_args()
    print(json.dumps(check_data(args.out,args.decode_images),indent=2))
