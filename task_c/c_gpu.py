"""One in-memory CUDA step per head on the same 32 train images. No test inference."""
import argparse
import os
from pathlib import Path

import torch
from plant_health.config import environment, read_config, seed_everything, write_json
from plant_health.datasets.manifest import ManifestDataset, Taxonomy
from plant_health.paths import ROOT
from plant_health.models.model import PlantHealthModel, load_checkpoint, parameter_counts
from plant_health.training.runtime import parameter_groups
from plant_health.training.losses import DiseaseLoss
from c_audit import BASE, BASE_SHA, MANIFEST, TAXONOMY, FUSIONS, digest, require
from tempfile import TemporaryDirectory


def step(name, images, labels, taxonomy):
    seed_everything(0)
    cfg = read_config('configs/disease.yaml', name, ['train.workers=0'])
    cfg['protocol']['purpose'] = 'development'
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = PlantHealthModel(cfg, 89).cuda().train()
    opt = torch.optim.AdamW(parameter_groups(model, cfg['train']))
    # This is an implementation check. No loss weight is chosen for production.
    loss_fn = DiseaseLoss(taxonomy, 'hierarchical', 1.).cuda()
    scaler = torch.amp.GradScaler('cuda', init_scale=512)
    old = model.disease_head.classifier.weight.detach().clone()
    with torch.autocast('cuda', dtype=torch.float16):
        pred = model(images)
        logits = pred['logits']
        loss, _ = loss_fn(logits.float(), labels)
    require(logits.shape == (32,89) and torch.isfinite(loss), 'Invalid output')
    if name != 'global_only':
        alpha = pred['attention']
        require(alpha.shape == (32,256), 'Grid mismatch')
        torch.testing.assert_close(alpha.float().sum(1), torch.ones(32,device='cuda'), atol=.001, rtol=0)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    require(norm > 0 and all(p.grad is None for p in model.parameters() if not p.requires_grad),
            'Gradient check failed')
    scaler.step(opt)
    scaler.update()
    require(not torch.equal(old,model.disease_head.classifier.weight),'No parameter update')
    model.eval()
    with torch.no_grad():
        before = model(images[:2])['logits'].cpu()
    peak = torch.cuda.max_memory_allocated()
    with TemporaryDirectory(dir='tmp') as tmp:
        path=Path(tmp)/'development.pt'
        torch.save(dict(config=cfg, state=model.state_dict(), taxonomy=taxonomy.classes,
                        species_classes=model.species_classes),path)
        restored,_=load_checkpoint(path,'cuda')
        with torch.no_grad():
            after=restored(images[:2])['logits'].cpu()
        torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-5)
    return dict(parameters=parameter_counts(model), max_reload_error=(after-before).abs().max().item(),
                logits_shape=list(logits.shape), peak_allocated_bytes_one_step=peak,
                grad_finite=True, classifier_updated=True)


def main(out):
    os.chdir(ROOT)
    require(torch.cuda.is_available() and digest(BASE)==BASE_SHA, 'Need CUDA and A base')
    seed_everything(0)
    taxonomy=Taxonomy.load(TAXONOMY)
    dataset=ManifestDataset(MANIFEST,'data/raw','train',224,train=True)
    idx=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(0))[:32].tolist()
    images=torch.stack([dataset[i]['image'] for i in idx]).cuda()
    labels=torch.tensor([dataset.rows[i]['class_id'] for i in idx],device='cuda')
    results={name:step(name,images,labels,taxonomy) for name in FUSIONS}
    write_json(out,dict(purpose='development', formal_evaluations=0,
                        environment=environment('cuda'), base_sha256=digest(BASE),
                        image_ids=[dataset.rows[i]['image_id'] for i in idx],
                        input_shape=list(images.shape), split='train', amp='float16',
                        treatments=results))
    print('All three training-batch and reload checks passed.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out.resolve())
