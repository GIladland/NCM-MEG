#!/usr/bin/env python3
"""Apply the frozen NCM-206 twelve-candidate policy to the +2 s prefix parent."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/evaluate_clean_coarse.py"


def build_source() -> str:
    source = SOURCE.read_text()

    def replace(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("prefix2s coarse source site changed: " + old[:120])
        source = source.replace(old, new)

    replace("p.add_argument('--pair',choices=['direct','content'],required=True)",
            "p.add_argument('--pair',choices=['prefix'],required=True)")
    replace("from clean_contender_support import validate_decoder,registration",
            "from validate_prefix2s_best import validate_decoder,registration")
    replace("ids=[206] if a.pair=='direct' else [207,208]", "ids=[256]")
    replace("output=ROOT/f'artifacts/clean_coarse_{a.pair}_v1'", "output=ROOT/'artifacts/prefix2s_coarse_v1'")
    replace("vocabulary=json.loads(Path(manifests[0]['data']['vocabulary_path']).read_text())['words'] if a.pair=='content' else []",
            "vocabulary=[]")
    replace("held=MEGOnlyRows(assets,np.load(assets/'validation_indices.npy'))",
            "held=MEGOnlyRows(assets,np.load(selection/'validation_indices.npy'))")
    replace(
        "positions=np.asarray([i for i,g in enumerate(held.groups) if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in {'11','12'}])",
        "audit138=json.loads((ROOT/'artifacts/NCM-138/result.json').read_text())\n"
        "    persistent_positions=np.asarray([r['row'] for r in audit138['rows'] if r['mode_collision_epochs']>=6],dtype=np.int64)\n"
        "    if len(persistent_positions)!=71:raise ValueError('frozen persistent71 membership changed')\n"
        "    positions=np.asarray([i for i,g in enumerate(held.groups) if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in {'11','12'}])",
    )
    replace(
        "full=panel(route,kind,held.sentences,held.groups,frequency,maps,sha(path));small=subset(full,positions)",
        "full=panel(route,kind,held.sentences,held.groups,frequency,maps,sha(path));small=subset(full,positions);persistent=subset(full,persistent_positions)",
    )
    replace(
        "small.update(update=60000,groups=held.groups[positions].tolist())",
        "small.update(update=60000,groups=held.groups[positions].tolist())\n"
        "        persistent.update(update=60000,groups=held.groups[persistent_positions].tolist(),panel='persistent71_scorer_only',selection_role='diagnostic_only_never_trains_or_selects')",
    )
    replace(
        "**panel_metrics(small,'validation94',expected_rows=94),**panel_metrics(anchor,'greedy400',expected_rows=400)",
        "**panel_metrics(small,'validation94',expected_rows=94),**panel_metrics(persistent,'persistent71',expected_rows=71),**panel_metrics(anchor,'greedy400',expected_rows=400)",
    )
    replace(
        "save(folder/'validation400.json',full);save(folder/'validation94.json',small)",
        "save(folder/'validation400.json',full);save(folder/'validation94.json',small);save(folder/'persistent71.json',persistent)",
    )
    replace(
        "for prefix in ['validation400','validation94','greedy400']:run.define_metric(prefix+'/*',step_metric='checkpoint_update')",
        "for prefix in ['validation400','validation94','persistent71','greedy400']:run.define_metric(prefix+'/*',step_metric='checkpoint_update')",
    )
    replace("print('VALID clean frozen '+str(ids))", "print('VALID prefix2s frozen '+str(ids))")
    compile(source, str(SOURCE), "exec")
    return source


def main() -> None:
    source = build_source()
    namespace = {"__name__": "prefix2s_coarse_runtime", "__file__": str(Path(__file__).resolve())}
    exec(compile(source, str(SOURCE), "exec"), namespace)
    sys.argv = [str(Path(__file__).resolve()), "--pair", "prefix", *sys.argv[1:]]
    namespace["main"]()


if __name__ == "__main__":
    main()
