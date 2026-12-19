"""Draw the three alternative fusion heads using independently checked parameter counts."""
import argparse
import json
from pathlib import Path
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle


def draw(checks, dest):
    counts = json.loads(Path(checks).read_text())['treatments']
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    ink, gray, rust, teal = '#132C42','#45566B','#AE4C21','#08766B'
    fig = Figure(figsize=(9,4.7),facecolor='white')
    ax = fig.add_axes([0,0,1,1], xlim=(0,900),ylim=(470,0))
    ax.axis('off')
    def txt(x,y,s,color=ink,size=12,bold=False,ha='center'):
        ax.text(x,y,s,color=color,fontsize=size,weight='bold' if bold else 'normal',
                ha=ha,va='center',linespacing=1.24)
    def box(x,y,w,h,color,edge='none'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=7',
                                     facecolor=color,edgecolor=edge,linewidth=1))
    def arrow(x,y,u,v,c=gray):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=c,
                                     linewidth=1.45,mutation_scale=12,shrinkA=0,shrinkB=0))
    def line(x,y,u,v,c=gray):
        ax.plot([x,u],[y,v],color=c,linewidth=1.4)
    for i in range(5):
        for j in range(5):
            ax.add_patch(Rectangle((28+11*j,11+11*i),9.5,9.5,fc=teal if i+j in (3,4,5) else '#9CB8B9'))
    txt(54,82,'224 × 224',gray,11)
    arrow(96,45,131,45)
    box(136,4,401,82,'#ECF1F6')
    txt(337,27,'Frozen species-adapted ViT-S/14',ink,13,True)
    box(151,44,371,32,'#D4EAE6')
    txt(337,60,'Trainable Q/V LoRA   ·   rank 8,  α = 16',teal,11.8,True)
    arrow(540,45,579,45)
    box(585,4,307,82,'#F5F7F9','#C1CCD5')
    txt(738,28,'CLS   384',ink,12.5,True)
    txt(738,60,'Patches   16 × 16 × 384',ink,12.5,True)
    line(738,86,738,104)
    line(145,104,738,104)
    for x,c,pale,method,name,desc,width in [
        (145,gray,'#EFF3F7','global_only','Global only','Use CLS directly',384),
        (441,rust,'#FDF1E9','mean_local','Mean local','Average raw patches',768),
        (738,teal,'#E5F4F0','full','Full','3 × 3 depthwise conv',768)]:
        w=283 if method=='full' else 270
        arrow(x,104,x,126,c)
        box(x-w/2,131,w,218,pale)
        txt(x,154,name,c,14,True)
        txt(x,185,desc,ink,12)
        if method=='full':
            txt(x,208,'GELU → residual + LN',ink,11.5)
            txt(x,232,'CLS-guided attention pool',ink,11.5)
        elif method=='mean_local':
            txt(x,216,'Fixed weight 1/256',gray,11.5)
        else:
            txt(x,216,'No patch pooling',gray,11.5)
        arrow(x,247,x,263,c)
        box(x-w/2+10,269,w-20,42,'white')
        txt(x,290,('CLS' if width==384 else 'CLS ‖ local')+'  →  '+str(width)+'-D',c,12,True)
        txt(x,330,f"{counts[method]['trainable']:,} trainable",ink,11.5)
        line(x,349,x,370,c)
    line(145,370,738,370)
    arrow(441,370,441,390)
    box(9,396,882,66,'#EFF3F7')
    txt(130,429,'Linear classifier',ink,12.5,True)
    arrow(241,429,275,429)
    txt(348,429,'89 logits',ink,12.5,True)
    arrow(417,429,450,429)
    txt(552,429,'Merge healthy\nprobabilities',gray,11.8)
    arrow(643,429,672,429)
    txt(782,429,'1 healthy class\n+ 59 diseases',ink,12.1,True)
    with rc_context({'pdf.fonttype':42}):
        fig.savefig(dest/'architecture.pdf', metadata={'CreationDate':None})
        fig.savefig(dest/'architecture.png',dpi=170)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checks',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    draw(args.checks,args.dest)
