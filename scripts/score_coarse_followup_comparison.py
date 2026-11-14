#!/usr/bin/env python3
"""Same frozen comparison recipe, with WER also visible in its HTML table."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    import json
    paired=ROOT/'artifacts/coarse_followup_v1'
    complete=json.loads((paired/'COMPLETED.json').read_text())
    if (complete.get('status')!='COMPLETED_HISTORICAL_DIAGNOSTIC' or not complete.get('all_400_rows')
        or not complete.get('all_six_conditions') or not complete.get('train_only_replay_passed')
        or complete.get('final_test_opened',True)):
        raise ValueError('Complete frozen paired result required before scoring')
    path=ROOT/'scripts/score_frozen_contender_tournament.py';source=path.read_text()
    old="'All-word F1','StrictF1'";new="'All-word F1','WER','StrictF1'"
    values='f"{x[\'f1_words\']:.5f}",f"{x[\'f1_content\']:.5f}"'
    replacement='f"{x[\'f1_words\']:.5f}",f"{x[\'wer\']:.5f}",f"{x[\'f1_content\']:.5f}"'
    if source.count(old)!=1 or source.count(values)!=1:raise ValueError('Original report layout changed')
    source=source.replace(old,new).replace(values,replacement)
    ns={'__name__':'registered_coarse_comparison_runtime','__file__':str(path)}
    exec(compile(source,str(path),'exec'),ns)
    sys.argv=[str(path),'--manifest',str(ROOT/'experiment-manifests/NCM-180.json')]
    ns['main']()


if __name__=='__main__':main()
