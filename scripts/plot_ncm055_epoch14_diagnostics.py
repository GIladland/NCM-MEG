#!/usr/bin/env python3
"""Render immutable archived metrics; no model loading or new evaluation."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


root = Path(__file__).resolve().parents[1]
out = root/'artifacts/NCM-070'
data = json.loads((out/'trajectory.json').read_text())
assert [d['epoch'] for d in data] == list(range(1,15))
assert all(d['subset_rows'] == 94 for d in data)
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'svg.fonttype':'none', 'axes.spines.top':False,
                     'axes.spines.right':False})
fig, axes = plt.subplots(1,2,figsize=(12,4.9),sharey=True)
conditions = [('matched','#1769aa','Matched MEG'),
              ('circular','#bd6b20','Circular'),
              ('shuffled','#8773ac','Shuffled'),
              ('frequency_prior','#656565','Frequency prior')]
for ax, key, title in zip(axes,
        ['full400_strict_f1','sherlock1_94_strict_f1'],
        ['All 400 historical development rows','94-row Sherlock1 subset of the same 400']):
    for condition, color, label in conditions:
        ax.plot([d['epoch'] for d in data], [d[key][condition] for d in data],
                color=color, label=label, lw=2 if condition=='matched' else 1.4,
                marker='o' if condition=='matched' else None, markersize=3,
                linestyle='--' if condition=='frequency_prior' else '-')
    best = max(data,key=lambda d:d[key]['matched'])
    ax.annotate(f"Best observed: epoch {best['epoch']} ({best[key]['matched']:.2%})",
        xy=(best['epoch'],best[key]['matched']),
        xytext=(0.05,0.54), textcoords='axes fraction', color='#1769aa',
        arrowprops={'arrowstyle':'->','color':'#1769aa'})
    ax.set(title=title,xlabel='Completed epoch',xlim=(.7,14.3),ylim=(0,.048))
    ax.set_xticks([1,3,5,7,9,11,14])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('Generated strict content-word F1')
fig.suptitle('NCM-055: 20,000 / 60,000 updates; exact continuation queued',fontsize=14,y=.98)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.5,.085),frameon=False)
fig.text(.5,.025,'Archived dropout-active generations. Development-exposed rows; no deterministic-greedy or saturation claim.',ha='center',fontsize=9,color='#555555')
fig.tight_layout(rect=(0,.15,1,.93))
for extension in ['svg','png']:
    fig.savefig(out/f'ncm055_full400_plus94_epoch14.{extension}',dpi=160)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out/'plot_provenance.json').write_text(json.dumps({'source_sha256':sha(__file__),
    'trajectory_sha256':sha(out/'trajectory.json'),'new_evaluation':False,
    'artifacts':{ext:sha(out/f'ncm055_full400_plus94_epoch14.{ext}') for ext in ['svg','png']}},indent=2)+'\n')
print(out/'ncm055_full400_plus94_epoch14.svg')
