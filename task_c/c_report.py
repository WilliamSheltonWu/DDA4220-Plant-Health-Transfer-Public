"""Build the quantitative section and a shareable evidence archive after all C runs."""
from pathlib import Path
from statistics import mean
import shutil
import zipfile
from c_audit import DECISION, digest, read, require

HERE = Path(__file__).resolve().parent
NAMES = {'global_only':'Global only','mean_local':'Mean local','full':'Full'}


def render(rows, pairs, occ, weight):
    primary = [r for r in pairs if r['metric']=='flat_macro_f1']
    stats = [r for r in occ['summary'] if r['group']=='all']
    delta = next(r for r in primary if r['method']=='full' and r['reference']=='mean_local')
    wins = sum(delta[f'seed{i}']>0 for i in range(3))
    changed = len({r['image_id'] for r in occ['records'] if r['target_changed']})
    top = sum(r['mean_delta']>0 for r in stats)
    stats.sort(key=lambda r: r['model_seed'])
    drops = ", ".join(f"{r['mean_delta']*100:+.2f}" for r in stats)
    outcome = ('The sign is consistent across seeds.' if wins==3 or
               all(delta[f'seed{i}']<0 for i in range(3)) else
               'The three runs do not agree on a strict ranking.')
    text = [
        r'\paragraph{Classification results.}',
        rf'With $\lambda={weight:g}$ fixed by validation, Full exceeded Mean local in {wins} of three runs. '
        rf'The mean paired difference in flat macro-F1 was \({delta["mean"]*100:+.2f}\) percentage points '
        rf'(sample SD {delta["sample_sd"]*100:.2f}). {outcome} '
        r'Figure~\ref{fig:c-abl} shows all three paired contrasts. '
        r'Table~\ref{tab:c-cost} reports the corresponding training costs.',
        r'\begin{figure}[htbp]\centering\includegraphics[width=.88\linewidth]{figures/ablation.pdf}',
        r'\caption{Flat macro-F1 for the same test split. Each difference pairs the same seed across heads.}\label{fig:c-abl}\end{figure}',
        r'\begin{table}[htbp]\centering',
        r'\caption{Trainable parameters, mean wall time and peak allocated memory across three runs. F1 scores are mean percentages.}\label{tab:c-cost}',
        r'\begin{tabular}{lrrrrr}\toprule Head & Trainable & Hours & Peak GiB & Flat F1 & Gated F1 \\ \midrule']
    for method,label in NAMES.items():
        group = [r for r in rows if r['method']==method]
        cost=mean(r['seconds_including_validation_and_export'] for r in group)/3600
        mem=max(r['peak_cuda_bytes_current_process'] for r in group)/(1024**3)
        flat=mean(r['flat_macro_f1'] for r in group)*100
        gate=mean(r['macro_f1'] for r in group)*100
        text.append(rf'{label} & {group[0]["trainable"]:,} & {cost:.2f} & {mem:.2f} & {flat:.2f} & {gate:.2f} \\')
    text += [r'\bottomrule\end{tabular}\end{table}',
             r'\paragraph{Sensitivity to patch removal.}',
             rf'The mean top-minus-random drop was positive for {top} of the three models. '
             rf'The respective means for seeds 0, 1 and 2 were {drops} percentage points. '
             rf'The original target differed between models on {changed} of 100 images. '
             r'Figure~\ref{fig:c-occ} shows the paired differences. Negative values mean the target probability fell less under top masking than under random masking. '
             r'This can happen when neighboring patches carry similar evidence or the global token dominates the decision. '
             r'Figure~\ref{fig:c-case} illustrates the cases selected by the prespecified rule.',
             r'\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{figures/occlusion.pdf}',
             r'\caption{Within-image contrasts for the common panel of 100 images. Each random reference averages ten masks of 26 patches.}\label{fig:c-occ}\end{figure}',
             r'\begin{figure}[p]\centering\includegraphics[width=.97\linewidth,height=.79\textheight,keepaspectratio]{figures/cases.pdf}',
             r'\caption{Full seed 0. For each nonempty correctness group we show the image closest to the median contrast and the minimum, removing duplicates. Each mask replaces 26 patches. Random drops average ten draws.}\label{fig:c-case}\end{figure}']
    cn = [f'# 局部融合与遮挡分析（λ = {weight:g}）','',
          '以下差值均按相同种子相减，单位为百分点。样本标准差按三个配对差值计算。','']
    for p in primary:
        values='、'.join(f"{100*p[f'seed{s}']:+.2f}" for s in range(3))
        cn.append(f"- {NAMES[p['method']]} 减 {NAMES[p['reference']]} 依次为 {values}，均值 {100*p['mean']:+.2f}，样本标准差 {100*p['sample_sd']:.2f}。")
    cn+=['','Mean 对 Global 的差异包含分类器加宽。Full 对 Mean 的差异同时包含卷积和注意力。','']
    for r in stats:
        cn.append(f"- Full seed{r['model_seed']} 的遮挡配对差均值 {100*r['mean_delta']:+.2f}，中位数 {100*r['median_delta']:+.2f}，正差 {r['positive_fraction']:.0%}，置乱后的平均下降 {100*r['mean_shuffle_drop']:+.2f}。")
    cn+=['',f'三组共用 100 张图，其中 {changed} 张图的原预测类别随模型改变。按 image_id 对齐，保留各自目标。','']
    for r in occ['cases']:
        cn.append(f"- {r['image_id']}（{r['selection']}）真值 {r['truth_coarse']}，预测 {r['target_coarse_class']}，配对差 {r['paired_delta']*100:+.2f}。")
    cn+=['','结合原图检查错误案例中的背景、遮挡和纹理。没有病斑分割标注，不能由敏感区域推断定位准确率。']
    return '\n'.join(text)+'\n','\n'.join(cn)+'\n'


def write(out,rows,pairs,occ):
    out=Path(out)
    require(len(rows)==9 and all(not r['demo'] and r['n']==3519 for r in rows)
            and len(pairs)==21 and len(occ['records'])==300
            and all(not r['demo'] for r in occ['records']), 'Expected full production data')
    doc,cn=render(rows,pairs,occ,read(DECISION)['disease_weight'])
    (out/'section.tex').write_text((HERE/'section.tex').read_text()+'\n'+doc,encoding='utf8')
    (out/'findings.md').write_text(cn,encoding='utf8')
    for p in ('neurips_2025.sty','preview.tex','figures/architecture.pdf'):
        shutil.copyfile(HERE/p,out/p)
    contents={}
    for p in out.rglob('*'):
        if p.is_file() and p.suffix in ('.csv','.md','.json','.tex','.sty','.pdf','.SHA256SUMS'):
            if p.name!='preview.pdf':
                contents[p.relative_to(out).as_posix()]=p
    for p in HERE.glob('*.py'):
        contents['code/'+p.name]=p
    for p in ('section.tex','figures/architecture.pdf','neurips_2025.sty','preview.tex','README.md'):
        contents['code/'+p]=HERE/p
    for row in rows:
        tag=f"{row['method']}_seed{row['seed']}"
        folder=Path('runs')/tag
        for p in folder.iterdir():
            if p.suffix in ('.json','.csv','.jsonl','.log'):
                contents[str(p)]=p
        for p in Path(row['metrics_path']).parent.iterdir():
            if p.suffix in ('.csv','.json') or p.name=='logits.pt':
                contents[str(p)]=p
        cfg=Path(f'plans/final/{tag}.yaml')
        contents[str(cfg)]=cfg
    contents['code/evidence/head_checks.json']=HERE/'evidence/head_checks.json'
    for name in ('data/manifests/plantwild.csv', 'data/metadata/plantwild_taxonomy.json'):
        contents[name]=Path(name)
    contents[str(DECISION)]=DECISION
    for p in Path('results/occlusion').glob('seed[012]/occlusion.json'):
        contents[str(p)]=p
        receipt = p.with_name('c_checkpoint.json')
        contents[str(receipt)] = receipt
    for case in occ['cases']:
        path=Path('results/occlusion/seed0')/case['figure']
        contents[str(path)]=path
    index=''.join(f'{digest(p)}  {k}\n' for k,p in sorted(contents.items()))
    dest=out.parent/('C_'+digest(out/'lock.json')[:10]+'.zip')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('SHA256SUMS',index)
        for key,p in sorted(contents.items()):
            z.write(p,key)
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None,'ZIP check failed')
    dest.with_suffix('.zip.sha256').write_text(f'{digest(dest)}  {dest.name}\n')
    print('Validated report bundle',dest)
