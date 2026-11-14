#!/usr/bin/env python3
"""Saved-output-only age comparison; no model or raw-MEG reads."""
from collections import Counter
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import save
from validate_clean_direct import sha

OUT = ROOT / 'campaign-status/ordered_prefix_20261108/full_activation_20261108'


def main():
    runs = {'clean_direct': [204, 205, 226], 'strict_words': [192],
            'balanced_words': [196], 'balanced_margin': [200]}
    result = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'analysis': 'Saved complete400 outputs at matched epochs; descriptive development evidence.',
              'new_generations': 0, 'optimizer_updates': 0, 'final_test_opened': False, 'runs': {}}
    population = None
    for name, ids in runs.items():
        points = []
        for number in ids:
            for path in sorted((ROOT / f'artifacts/NCM-{number:03d}').glob('held_full_400_epoch_*.json')):
                panel = json.loads(path.read_text())
                if len(panel['targets']) != 400:
                    raise ValueError('Incomplete400 panel')
                current = (panel['targets'], panel['groups'])
                if population is None:
                    population = current
                elif current != population:
                    raise ValueError('Different population')
                output = panel['outputs']['matched']
                counts = Counter(output)
                normalized = Counter(' '.join(text.casefold().split()) for text in output)
                c = panel['collapse_diagnostics']['matched']
                s = panel['strict_f1']
                w = panel['secondary_metrics']
                points.append({'experiment': number, 'epoch': panel['epoch'], 'update': panel['update'],
                    'content_matched': s['matched'], 'content_shuffled': s['shuffled'],
                    'content_uplift': s['matched'] - s['shuffled'],
                    'all_word_matched': w['matched']['all_word_macro_f1'],
                    'all_word_shuffled': w['shuffled']['all_word_macro_f1'],
                    'unique': c['unique_outputs'], 'effective_modes': c['effective_modes'],
                    'top1': c['top1_fraction'], 'top5': c['top5_fraction'], 'top10': c['top10_fraction'],
                    'repeated_sentence_group_rows': sum(count for count in counts.values() if count >= 2),
                    'duplicate_outputs_beyond_first': sum(count - 1 for count in counts.values()),
                    'normalized_unique': len(normalized),
                    'normalized_top1': max(normalized.values()) / 400,
                    'top_sentences': counts.most_common(3),
                    'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
        result['runs'][name] = sorted(points, key=lambda point: point['epoch'])
    save(OUT / 'collapse_age_comparison.json', result)
    for name, points in result['runs'].items():
        print(name)
        for point in points:
            if point['epoch'] in [1, 5, 10, 20, 23, 30, 39, 40, 42, 43, 50, 60, 70, 72, 80] or point == points[-1]:
                print(json.dumps({key: point[key] for key in ['epoch', 'update', 'content_matched',
                    'content_uplift', 'unique', 'effective_modes', 'top1', 'top5',
                    'repeated_sentence_group_rows', 'normalized_unique', 'normalized_top1']}))


if __name__ == '__main__':
    main()
