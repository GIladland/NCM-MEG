"""Static scientific plot of existing native validation278 checkpoints."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
rows = json.loads((ROOT/'points.json').read_text())
analysis = json.loads((ROOT/'analysis.json').read_text())
colors = {
    'O768':'#3971bc','O3072':'#7048a8','DIRECT':'#287e79','T5':'#db8a17',
    'noADA_combined':'#ba5058','noADA_pooled':'#8a7767',
    'noADA_temporal':'#9b5793','contrastive_only':'#3b8b3f',
}
labels = {
    'O768':'O768 + ADA','O3072':'O3072 + ADA','DIRECT':'Pooled + ADA','T5':'T5',
    'noADA_combined':'No ADA combined','noADA_pooled':'No ADA pooled',
    'noADA_temporal':'No ADA temporal','contrastive_only':'ADA contrastive only',
}
fig, ax = plt.subplots(figsize=(10.8,7.6))
fig.subplots_adjust(left=.10,right=.98,top=.86,bottom=.16)
fig.patch.set_facecolor('#fafbfc');ax.set_facecolor('white')
for name,color in colors.items():
    points=[r for r in rows if r[0]==name]
    ax.scatter([p[3] for p in points],[p[4] for p in points],s=29,alpha=.67,
               c=color,label=labels[name],edgecolors='white',linewidths=.35)
for total in [.08,.10]:
    ax.plot([0,.022],[total,total-.022],color='#a7adb5',ls='--',lw=1,zorder=0)
    ax.text(.0004,total+.0007,f'content + all-word = {total:.2f}',fontsize=8,color='#707781')
front=analysis['native_pareto_frontier']
ax.plot([p['content'] for p in front],[p['allword'] for p in front],color='#252b35',
        lw=1.25,alpha=.75,label='Observed raw-F1 frontier')
highlights=[('O3072',8,'O3072 e8',(-28,24)),('DIRECT',17,'DIRECT e17',(-95,-20)),
            ('T5',24,'T5 e24',(-70,27)),('contrastive_only',8,'Contrastive e8',(-105,6))]
for name,epoch,label,offset in highlights:
    p=next(r for r in rows if r[0]==name and r[1]==epoch)
    ax.scatter([p[3]],[p[4]],s=86,facecolors='none',edgecolors=colors[name],lw=1.8)
    ax.annotate(label,(p[3],p[4]),xytext=offset,textcoords='offset points',fontsize=9,
                arrowprops={'arrowstyle':'-','color':'#777','lw':.7})
ax.set(xlim=(-.0005,.022),ylim=(.055,.105),xlabel='Matched strict-content F1',ylabel='Matched all-word F1')
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
ax.grid(alpha=.14);ax.set_axisbelow(True)
for spine in ['top','right']: ax.spines[spine].set_visible(False)
ax.legend(loc='lower right',ncol=2,fontsize=8.5,framealpha=.95)
ax.set_title('Content and all-word F1 do not obey a fixed-sum tradeoff',loc='left',fontsize=15,pad=34)
ax.text(0,1.035,f"181 saved native checkpoints · 8 arms · same 278 rows · correlation r = {analysis['native_summary']['pearson']:.2f}",
        transform=ax.transAxes,fontsize=10,color='#58606c')
fig.text(.02,.025,'Seed82 development results; epochs are correlated. Raw-F1 frontier is descriptive, not a model-selection rule.\nCollapse and control uplift are deliberately excluded from these axes.',fontsize=8.5,color='#58606c')
fig.savefig(ROOT/'content_vs_allword.svg',bbox_inches='tight')
fig.savefig(ROOT/'content_vs_allword.png',dpi=180,bbox_inches='tight')
plt.close(fig)
print(ROOT/'content_vs_allword.svg')
