#!/usr/bin/env python3
"""Plot existing ADA supervision telemetry without fitting or model inference."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#6b6b6b']


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def finish(epoch, rows, exact=False):
    mean = lambda key: statistics.mean(row[key] for row in rows)
    cosine, contrastive, ce, total = [mean(k) for k in ('cosine', 'contrastive', 'ce', 'total')]
    return {'epoch': epoch, 'samples': len(rows), 'exact_epoch_mean': exact,
            'cosine': cosine, 'contrastive': contrastive, 'ce': ce, 'total': total,
            'weighted_cosine': 3*cosine, 'weighted_contrastive': 2*contrastive,
            'weighted_ADA': 3*cosine+2*contrastive,
            'ADA_fraction': (3*cosine+2*contrastive)/total,
            'implied_training_cosine_similarity': 1-cosine}


def historical_series(record):
    groups = defaultdict(list)
    # One numeric sample per update. The stable W&B run is shared across exact
    # continuations; do not count resume duplicates as additional observations.
    updates = {}
    for r in record['wandb_training']['training_minibatch_samples']:
        keys = ['optimizer_update', 'train/epoch', 'train/cosine',
                'train/contrastive', 'train/code', 'train/total']
        if all(finite(r.get(k)) for k in keys):
            updates[int(r['optimizer_update'])] = r
    for update, r in sorted(updates.items()):
        groups[int(r['train/epoch'])].append({'cosine': r['train/cosine'],
            'contrastive': r['train/contrastive'], 'ce': r['train/code'], 'total': r['train/total']})
    return [finish(e, rows) for e, rows in sorted(groups.items())]


def latest_table(lines, records):
    lines.extend(['', '| Run | Epoch (logged batches if sampled) | Cosine raw / ×3 | Contrastive raw / ×2 | Decoder CE | Total | ADA share |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for record in records:
        p = record['points'][-1]
        epoch = str(p['epoch']) if p['exact_epoch_mean'] else f"{p['epoch']} ({p['samples']})"
        lines.append(f"| {record['label']} | {epoch} | {p['cosine']:.5f} / {p['weighted_cosine']:.5f} | {p['contrastive']:.5f} / {p['weighted_contrastive']:.5f} | {p['ce']:.5f} | {p['total']:.5f} | {p['ADA_fraction']:.1%} |")


def prepare(historical, current, out):
    old = json.loads(historical.read_text())
    new = json.loads(current.read_text())
    result = {'historical_observed_at': old['observed_at_utc'],
              'current_observed_at': new['observed_at_utc'],
              'historical': [], 'current': [], 'new_inference': False,
              'confirmation_opened': False, 'uniform_8way_reference': math.log(8),
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [historical, current]}}
    for label, eid, marker in [('Ordered768', '237', 16), ('Ordered3072', '241', None),
                               ('Direct (204→205→226)', '204', 43),
                               ('Strict-word NCM', '192', 23)]:
        result['historical'].append({'label': label, 'experiment': eid,
            'marker_epoch': marker, 'points': historical_series(old['runs'][eid]),
            'source': old['runs'][eid]['wandb_training']['url']})
    for label, record in new['families'].items():
        points = []
        for r in record['training_epoch_means']:
            c = r['complete_epoch_means']
            p = finish(r['epoch'], [{'cosine': c['cosine'], 'contrastive': c['contrastive'],
                                     'ce': c['code_CE'], 'total': c['total']}], exact=True)
            p.update(update=r['update'], rows=r['rows'])
            # Verify reductions/reconstruction instead of deriving weights from
            # an unknown logged objective.
            for key in ['weighted_cosine', 'weighted_contrastive']:
                if abs(c[key]-p[key]) > 1e-5:
                    raise ValueError('Unexpected supervision weights: ' + label)
            if abs(c['weighted_code_CE']+c['weighted_cosine']+c['weighted_contrastive']+
                   c['weighted_strict_presence']-c['total']) > 1e-5:
                raise ValueError('Objective reconstruction failed: ' + label)
            points.append(p)
        result['current'].append({'label': label, 'experiment': record['experiment'], 'points': points})
    (out/'plot_data.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# ADA cosine and contrastive loss review', '',
        'Ordered768 is included in the registered no-ADA COMBINED arm (NCM298/302 full runs). This review reads existing telemetry only; it launches no fitting, model inference, or protected-panel evaluation.', '',
        'These are TRAINING losses. Historical curves average available logged minibatches per epoch; they are not full-epoch means. Current-trial curves are exact complete training-pass means with train-mode dropout. Neither group has logged held-validation cosine/contrastive trajectories. Validation278 records currently contain code/token CE and controls only.', '',
        'Generated lexical endpoints and complete collapse/control reports remain in the [fixed varsity report](../varsity_level_loss_20261110/report.md) and [current loss review](../principled_loss_review_20261111/report.md). This plot does not select an epoch or rank decoder systems from training loss.', '',
        '## Historical varsity training lineages', '',
        f"W&B observation: {old['observed_at_utc']}. Direct is one stable training trajectory shared by204/205/226, not three independent runs. NCM206 uses204 weights with a different frozen decoding procedure and therefore shares its training-loss history. Dots mark the epochs containing fixed lexical benchmarks; the loss at a dot is an average of sampled minibatches during that epoch, not a loss measured on the exact frozen checkpoint. Terminal historical epochs may be partial; the table shows logged-batch counts, and a one-sample tail should not be interpreted as an epoch trend."]
    latest_table(lines, result['historical'])
    lines += ['', '## Current PrincipledNCM trials', '', 'Observed '+new['observed_at_utc']+'. Complete training-pass means; the epoch evaluation may still be in progress at the newest pass. Different runs are at different budgets. T5 token CE and NCM code CE have different target spaces.']
    latest_table(lines, result['current'])
    lines += ['', '## Cosine/contrastive tradeoff', '',
        '| Series | Minimum cosine loss (epoch) | Latest cosine loss | Latest contrastive loss |',
        '|---|---:|---:|---:|']
    for category in ['historical', 'current']:
        for record in result[category]:
            best = min(record['points'], key=lambda p: p['cosine'])
            latest = record['points'][-1]
            lines.append(f"| {category}: {record['label']} | {best['cosine']:.5f} ({best['epoch']}) | {latest['cosine']:.5f} | {latest['contrastive']:.5f} |")
    lines += ['', 'Every displayed run reaches its minimum training cosine loss around epochs4–6 and then drifts upward, while contrastive loss generally continues downward. For historical ordered768, implied sampled-training cosine similarity changes from approximately.847 at epoch4 to.775 at epoch42; current O768 goes from.845 at epoch4 to.811 at epoch20. These are training quantities, not held-MEG cosine scores.', '',
        'This is consistent with competing multi-task objectives. Contrastive learning can improve discrimination while decreasing absolute cosine alignment, particularly with correlated/anisotropic target embeddings; the generator objective can also reshape the shared encoder. The trajectories do not identify which objective causes the drift. Per-term gradients and fixed validation candidate sets are required to distinguish these explanations. The current3/2 weights have not been established as optimal by a registered weight ablation.', '',
        '## Interpretation', '',
        'The weighted ADA share is (3×cosine + 2×contrastive)/total. It is a share of the objective VALUE, not a measurement of gradient magnitude, conflicting gradients, causal information, or importance. Compare component gradients before claiming that a term dominates optimization.', '',
        'T5 has a smaller ADA objective-value fraction partly because its text-token CE is numerically larger than NCM code CE. This does not establish weaker ADA gradients or more neural information in either system.', '',
        f"For orientation, a uniform8-candidate prediction has contrastive CE ln(8)={math.log(8):.6f}. The objective uses symmetric in-batch CE at temperature.07, generally eight candidates per microbatch; the last smaller batch has a different baseline. This is not a shuffled-MEG empirical null or a statistical significance threshold. ADA targets can be mutually similar and negatives can be intrinsically difficult.", '',
        'Cosine loss is1−cosine similarity per training row; its complement in these averages is implied training similarity, not held-MEG performance. Improving this objective can coexist with weak literal generation. Contrastive loss has a nonzero floor determined by target geometry, batch composition and temperature, so its failure to reach zero alone does not prove insufficient optimization.', '',
        'The next causal comparison is the registered fresh no-ADA ablation. Any weight sweep would need separate registrations and fresh training. The most useful additional diagnostics would be validation-only matched/shuffled ADA cosine and retrieval losses under fixed candidate sets, plus per-loss gradient norms/alignment on a fixed training probe. Neither diagnostic is fabricated from the existing logs or launched by this plot request. Existing model sources, weights and budgets are unchanged.', '',
        'A prospective next experiment could complete a2x2 ablation: current cosine+contrastive, noADA, cosine-only, and contrastive-only. The first two are already registered; the last two are recommendations only, not registered or launched here. Use the generated lexical/control endpoint to choose loss weights rather than minimizing ADA loss alone.', '',
        '## Provenance', '', json.dumps(result['source_sha256'], indent=2)]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return result


def plot(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    for category, title in [('historical', 'Varsity training lineages'),
                            ('current', 'Current PrincipledNCM trials')]:
        records = data[category]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
        handles = []
        for color, record in zip(COLORS, records):
            points = record['points']
            x = [p['epoch'] for p in points]
            for ax, key in zip(axes.flat, ['cosine', 'contrastive', 'weighted_contrastive', 'ADA_fraction']):
                y = [p[key] for p in points]
                line, = ax.plot(x, y, color=color, lw=1.8, label=record['label'])
                if ax is axes[0,0]:
                    handles.append(line)
                if record.get('marker_epoch') in x:
                    index = x.index(record['marker_epoch'])
                    ax.scatter([x[index]], [y[index]], s=34, color=color, edgecolor='white', linewidth=.7, zorder=5)
                ax.grid(alpha=.18)
                ax.set_xlabel('Training epoch')
            axes[1,0].plot(x, [p['weighted_cosine'] for p in points], color=color, lw=1.5, ls='--')
        axes[0,0].set(title='Raw ADA cosine loss (lower is better)', ylabel='1 − cosine similarity', ylim=(0, None))
        axes[0,1].set(title='Raw symmetric ADA contrastive loss', ylabel='Contrastive CE (temperature 0.07)', ylim=(0, None))
        axes[0,1].axhline(math.log(8), color='#555555', lw=1, ls=':')
        axes[0,1].text(.98, .93, 'Dotted: uniform 8-way CE = 2.079', ha='right', va='top',
                       transform=axes[0,1].transAxes, fontsize=9)
        axes[1,0].set(title='Weighted ADA terms in the objective', ylabel='Solid: 2×contrastive; dashed: 3×cosine', ylim=(0, None))
        axes[1,1].set(title='ADA share of total training objective value', ylabel='(3×cosine + 2×contrastive) / total', ylim=(0, 1))
        axes[1,1].yaxis.set_major_formatter(mtick.PercentFormatter(1))
        detail = ('Logged minibatch means; dots mark varsity epochs; snapshot '+data['historical_observed_at'][:16]+' UTC'
                  if category == 'historical' else 'Complete training-pass means; snapshot '+data['current_observed_at'][:16]+' UTC')
        fig.suptitle(title+' | seed82\n'+detail, fontsize=14, y=.98)
        fig.legend(handles, [r['label'] for r in records], loc='upper center', bbox_to_anchor=(.5,.905), ncol=4, frameon=False)
        fig.text(.5,.018, 'Training only. Validation ADA losses were not logged. Objective-value shares do not measure gradient dominance.', ha='center', fontsize=9, color='#555555')
        fig.subplots_adjust(left=.075, right=.97, bottom=.09, top=.82, hspace=.40, wspace=.25)
        fig.savefig(out/f'{category}_ada_losses.png', dpi=180)
        fig.savefig(out/f'{category}_ada_losses.svg')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--historical', type=Path)
    parser.add_argument('--current', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        data = json.loads((args.output/'plot_data.json').read_text())
        plot(data, args.output)
    else:
        data = prepare(args.historical, args.current, args.output)
    print(json.dumps({'output': str(args.output), 'current_epochs':
        {r['label']: r['points'][-1]['epoch'] for r in data['current']}}))


if __name__ == '__main__':
    main()
