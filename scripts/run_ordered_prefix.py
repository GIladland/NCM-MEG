#!/usr/bin/env python3
"""New architecture on the pinned clean trainer, independent restart per gate."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]


def build_source():
    from run_collapse_day import build_source as original
    source = original()
    source = source.replace('from validate_collapse_day import validate',
        'from validate_ordered_prefix import validate\nfrom brainncm.ordered_prefix import PackedMEG, HybridPrefix, predict_dataset')
    site = '    vocabulary_record = json.loads(Path(m["data"]["vocabulary_path"]).read_text())'
    if source.count(site) != 1:
        raise ValueError('Architecture installation site changed')
    source = source.replace(site, '    conformer = PackedMEG(conformer, m["architecture"]["mode"]).to(device)\n'
        '    bridge = HybridPrefix(bridge, m["architecture"]["side_width"]).to(device)\n' + site)
    if 'ncm034_epoch20' in source or 'saved_parent' in source:
        raise ValueError('Forbidden local initialization')
    compile(source, 'ordered_prefix_runtime', 'exec')
    return source


def main():
    source = (ROOT / 'scripts/run_collapse_day.py').read_text()
    source = source.replace('from validate_collapse_day import audit, OUT', 'from validate_ordered_prefix import audit, OUT')
    source = source.replace('from brainncm.collapse_day_objective import training_step', 'from brainncm.ordered_prefix import training_step')
    ns = {'__name__': 'ordered_prefix_driver', '__file__': str(Path(__file__).resolve())}
    exec(compile(source, 'ordered_prefix_driver', 'exec'), ns)
    ns['build_source'] = build_source
    ns['main']()


if __name__ == '__main__':
    main()
