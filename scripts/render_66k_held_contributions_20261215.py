"""Plot whole-prefix and single-refinement sensitivity from the sealed evidence."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROUTES = ('ADA', 'Contextual T5', 'Temporal', 'Joint')


def render(result, path):
    rows = result['interventions']
    whole = {r['route']: r for r in rows if r['level'] is None}
    single = {(r['route'], r['level']): r for r in rows if r['level'] is not None}
    baseline = result['baseline']['pooled']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1), layout='constrained')
    fig.suptitle('66k epoch 28 · held-out prefix interventions', fontsize=17, fontweight='bold')
    labels = [f"{r} ({result['route_token_counts'][r]} tokens)" for r in ROUTES]
    x = np.arange(len(ROUTES))
    metrics = [('content_f1','Content-word F1', '#275d93'), ('all_word_f1','All-word F1', '#b15b31')]
    ax = axes[0, 0]
    for j, (metric, label, color) in enumerate(metrics):
        values = [100*(whole[r]['metrics']['pooled'][metric] - baseline[metric]) for r in ROUTES]
        ax.barh(x + (j - .5)*.31, values, height=.29, label=label, color=color)
    ax.set(yticks=x, yticklabels=labels, xlabel='Change from matched decoding (percentage points)',
           title='Whole-route substitutions')
    ax.invert_yaxis()
    ax.axvline(0, color='#4a4a4a', linewidth=.8)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    ax.barh(x-.155, [-whole[r]['content_hits']['lost'] for r in ROUTES], height=.29,
            color='#a8374a', label='Lost')
    ax.barh(x+.155, [whole[r]['content_hits']['gained'] for r in ROUTES], height=.29,
            color='#2c8360', label='Gained')
    ax.set(yticks=x, yticklabels=labels, xlabel='Count across 345 utterances',
           title='Correct content tokens lost and gained')
    ax.invert_yaxis()
    ax.axvline(0, color='#4a4a4a', linewidth=.8)
    ax.legend(frameon=False, fontsize=9)

    for ax, title, field, diverging in [
        (axes[1, 0], 'Codes changed at the intervention level', 'codes', False),
        (axes[1, 1], 'Final content F1 after a single-level substitution', 'f1', True),
    ]:
        ax.set_title(title, fontsize=11)
        if len(single) != 36:
            ax.axis('off')
            ax.text(.5, .5, 'Single-level analysis pending', ha='center', va='center', transform=ax.transAxes)
            continue
        def cell(route, level):
            r = single[(route, level)]
            if field == 'codes':
                return 100*r['code_fraction_changed_by_level'][level-1]
            return 100*(r['metrics']['pooled']['content_f1'] - baseline['content_f1'])
        mat = np.array([[cell(r, level) for level in range(1, 10)] for r in ROUTES])
        lim = max(float(np.abs(mat).max()), .01)
        image = ax.imshow(mat, cmap='RdBu_r' if diverging else 'Blues',
                          vmin=-lim if diverging else 0, vmax=lim, aspect='auto')
        ax.set(xticks=np.arange(9), xticklabels=np.arange(1, 10),
               yticks=x, yticklabels=ROUTES, xlabel='NCM refinement level')
        fig.colorbar(image, ax=ax, label='F1 change (pp)' if diverging else 'Codes changed (%)',
                     fraction=.043, pad=.03)
    fig.supxlabel('345 held-out utterances · fixed within-recording donors · '
                  'joint effects can differ from the sum of individual routes', fontsize=9)
    temp = path.with_name(path.stem + '.tmp' + path.suffix)
    fig.savefig(temp, dpi=175)
    plt.close(fig)
    temp.replace(path)
