#!/usr/bin/env python3
"""Aggregate every frozen condition without selecting or hiding negative effects."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from diagnose_varsity_level_loss import read, save, sha, LEVELS


def effect_rows(intact, altered, control):
    return ((intact[control] - intact['matched']) -
            (altered[control] - altered['matched']))


def paired_summary(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.shape != (55, 9) or not np.isfinite(rows).all():raise ValueError('Incomplete55/9 contrasts')
    rng = np.random.default_rng(820294)
    means = rows[rng.integers(0, len(rows), (2000, len(rows)))].mean(1)
    weights = np.asarray(LEVELS) / sum(LEVELS)
    total = rows @ weights
    ci = np.quantile(means, [.025, .975], axis=0)
    total_ci = np.quantile(means @ weights, [.025, .975])
    return {'mean': rows.mean(0).tolist(), 'pointwise95_lower': ci[0].tolist(), 'pointwise95_upper': ci[1].tolist(),
        'position_weighted_mean': float(total.mean()), 'position_weighted_pointwise95': total_ci.tolist()}


def main():
    m = read(ROOT / 'experiment-manifests/NCM-294.json')
    mh = sha(ROOT / 'experiment-manifests/NCM-294.json')
    output = Path(m['artifact_root'])
    results = {}
    controls = ['shuffled', 'circular', 'duration_matched', 'absent']
    for model in m['models']:
        folder = output / model
        result = read(folder / 'result.json')
        if result['manifest_sha256'] != mh or result['status'] != 'COMPLETED_FROZEN_DIAGNOSTIC':
            raise ValueError('Wrong or incomplete model result')
        records = {}
        for identity, info in result['conditions'].items():
            path = ROOT / info['row_scores_file']
            if sha(path) != info['row_scores_sha256']:raise ValueError('Row score drift')
            rec = read(path)
            records[identity] = {k: np.asarray(v) for k, v in rec['row_losses'].items()}
        intact = records['intact_seed49']
        names = list(dict.fromkeys(x['name'] for x in m['conditions'] if x['name'] != 'intact'))
        by_name = {}
        for name in names:
            settings = [x for x in m['conditions'] if x['name'] == name]
            averaged = {c: np.mean([records[f"{name}_seed{x['seed']}"][c] for x in settings], axis=0)
                        for c in m['controls']}
            by_name[name] = {'seeds': [x['seed'] for x in settings],
                'absolute_NLL': {c: a.mean(0).tolist() for c, a in averaged.items()},
                'alignment_benefit': {c: (averaged[c] - averaged['matched']).mean(0).tolist() for c in controls},
                'property_effect': {c: paired_summary(effect_rows(intact, averaged, c)) for c in controls}}
            if name.startswith(('remove_', 'mask_')):
                ref = 'energy_' + name.split('_', 1)[1]
                ref_rows = records[ref + '_seed49']
                by_name[name]['energy_control_adjusted_property_effect'] = {
                    c: paired_summary(effect_rows(intact, averaged, c) - effect_rows(intact, ref_rows, c)) for c in controls}
        results[model] = {'identity': {k: result[k] for k in ['update', 'epoch_cursor', 'exact_varsity_point', 'rows', 'group']},
            'intact_absolute_NLL': {c: a.mean(0).tolist() for c, a in intact.items()},
            'intact_alignment_benefit': {c: (intact[c] - intact['matched']).mean(0).tolist() for c in controls},
            'properties': by_name}
    save(output / 'summary.json', {'manifest_sha256': mh, 'models': results,
        'new_generations': 0, 'optimizer_updates': 0, 'confirmation_opened': False,
        'uncertainty': m['measurement']['uncertainty']})
    lines = ['# MEG properties → NCM refinement levels', '',
        'NCM-294: frozen developmental diagnostic on55 Sherlock1/session11/run2 rows. The345-row trials confirmation panel was not accessed. No new generations or training updates.', '',
        'Positive property effect = intact alignment benefit minus perturbed alignment benefit. Units are nats/code; earlier teacher codes are held correct and fixed. Negative values and all controls are retained. Interventions measure model sensitivity, not causal brain functions or additive information fractions.', '',
        'Paired intervals are pointwise row-bootstrap95% intervals conditional on one recording and the fixed perturbation seeds. They do not establish across-session effects or multiplicity-adjusted significance.', '']
    weights = np.asarray(LEVELS) / sum(LEVELS)
    for model, r in results.items():
        lines += ['## ' + model, '', 'Checkpoint identity: ' + json.dumps(r['identity']), '',
            'NCM206 uses its exact varsity parent; ordered768 is the later retained update60000 endpoint, not epoch16. Baseline lexical and collapse context remains in the separately saved varsity-generation report; this loss study does not select a new model.', '',
            '### Absolute intact losses and alignment benefit', '',
            '| Level | Matched | Shuffled | Circular | Duration-matched | Absent | Shuffle−matched |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for j in range(9):
            vals=[r['intact_absolute_NLL'][c][j] for c in ['matched','shuffled','circular','duration_matched','absent']]
            lines.append(f'| L{j} | '+' | '.join(f'{x:.6f}' for x in vals)+f" | {r['intact_alignment_benefit']['shuffled'][j]:+.6f} |")
        lines += ['', '### Complete property contrasts', '',
            '| Intervention | Control | Weighted mean effect | Pointwise95% interval |', '|---|---|---:|---|']
        for name, rprop in r['properties'].items():
            for c in controls:
                e = rprop['property_effect'][c];lo,hi=e['position_weighted_pointwise95']
                lines.append(f"| {name} | {c} | {e['position_weighted_mean']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
        for name, rprop in r['properties'].items():
            lines += ['', '### ' + name, '', '| Level | Matched NLL | Shuffled NLL | Alignment benefit | Property effect | Pointwise95% interval |',
                '|---|---:|---:|---:|---:|---|']
            e = rprop['property_effect']['shuffled']
            for j in range(9):
                lines.append(f"| L{j} | {rprop['absolute_NLL']['matched'][j]:.6f} | {rprop['absolute_NLL']['shuffled'][j]:.6f} | {rprop['alignment_benefit']['shuffled'][j]:+.6f} | {e['mean'][j]:+.6f} | [{e['pointwise95_lower'][j]:+.6f}, {e['pointwise95_upper'][j]:+.6f}] |")
            if 'energy_control_adjusted_property_effect' in rprop:
                e = rprop['energy_control_adjusted_property_effect']['shuffled']
                lines += ['', 'Energy-control-adjusted per-level effects: ' + ', '.join(f'L{j} {v:+.6f}' for j,v in enumerate(e['mean']))]
        lines += ['', 'All absolute NLLs, seed-specific row scores, duration/circular/absent contrasts, paired intervals and energy-adjusted contrasts are retained in summary.json and the immutable per-condition files.', '']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for control in ['shuffled', 'duration_matched']:
        fig, axes = plt.subplots(1, len(results), figsize=(15, 9), constrained_layout=True)
        all_values = [np.asarray([p['property_effect'][control]['mean'] for p in r['properties'].values()]) for r in results.values()]
        limit = max(float(abs(a).max()) for a in all_values) or .001
        for ax, (model, r), values in zip(np.atleast_1d(axes), results.items(), all_values):
            im = ax.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
            ax.set_xticks(range(9), labels=[f'L{j}' for j in range(9)])
            ax.set_yticks(range(len(r['properties'])), labels=list(r['properties']))
            ax.set_title(model.replace('_', ' '))
            ax.set_xlabel('Code refinement level (coarse → fine)')
        fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), label='Intact − perturbed MEG alignment benefit (nats/code)')
        fig.suptitle(f'MEG property dependence relative to {control};55 development rows, one recording')
        fig.savefig(output / f'property_level_{control}.png', dpi=180)
        fig.savefig(output / f'property_level_{control}.svg')
        plt.close(fig)
    save(output / 'COMPLETED.json', {'status': 'COMPLETED_FROZEN_DIAGNOSTIC', 'manifest_sha256': mh,
        'summary_sha256': sha(output / 'summary.json'), 'report_sha256': sha(output / 'report.md'),
        'models': list(results), 'rows': 55, 'confirmation_opened': False, 'final_test_opened': False})
    print(json.dumps({'status': 'COMPLETED', 'report': str(output / 'report.md')}))


if __name__ == '__main__':main()
