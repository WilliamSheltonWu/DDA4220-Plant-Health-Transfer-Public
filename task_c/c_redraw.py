"""Recreate four PDFs from a verified, unpacked report without model weights."""
import argparse
import csv
import json
from pathlib import Path
from matplotlib import rc_context
from c_audit import digest, require
import c_ablation
import c_figure
import c_occlusion


def redraw(root, dest):
    root, dest = Path(root).resolve(), Path(dest).resolve()
    require(not dest.exists(), 'Choose a new output directory')
    for line in (root/'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        path = (root/name).resolve()
        require(path.is_relative_to(root) and path.is_file() and digest(path)==checksum,
                f'Check archive file {name}')
    with (root/'local_ablation.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        require(row['demo']=='False' and row['n']=='3519' and row['dataset']=='plantwild',
                'Expected formal PlantWild results')
        row['demo'] = False
        row['seed'] = int(row['seed'])
        for metric in c_ablation.METRICS:
            row[metric] = float(row[metric])
    pairs = c_ablation._pair(rows)
    records = []
    for seed in range(3):
        group = c_occlusion._load(root, seed, False)
        sha = next(r['checkpoint_sha256'] for r in rows if r['method']=='full' and r['seed']==seed)
        receipt = json.loads((root/f'results/occlusion/seed{seed}/c_checkpoint.json').read_text())
        require(receipt['sha256']==sha, f'Wrong model for occlusion seed {seed}')
        records.append(group)
    summary = [s for i, group in enumerate(records)
               for s in c_occlusion._summarize(group, i, False)]
    cases = c_occlusion._select_cases(records[0])
    dest.mkdir(parents=True)
    c_figure.draw(root/'code/evidence/head_checks.json', dest)
    c_ablation._plot(rows, pairs, dest/'ablation.pdf', False)
    with rc_context({'pdf.fonttype':42}):
        c_occlusion._distribution(summary, sum(records, []), dest/'occlusion.pdf', False)
        c_occlusion._panels(root/'results/occlusion/seed0', cases, dest/'cases.pdf', False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_root',type=Path)
    parser.add_argument('new_directory',type=Path)
    args=parser.parse_args()
    redraw(args.archive_root, args.new_directory)
