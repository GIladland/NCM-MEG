#!/usr/bin/env python3
"""Require completed variety factorial; apply unchanged semantic recipe with WER."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    d=json.loads((ROOT/'artifacts/lexical_variety_v1/COMPLETED.json').read_text())
    if d.get('status')!='COMPLETED_HISTORICAL_DIAGNOSTIC' or not all(d.get(k) for k in ['all_400_rows','all_six_conditions','train_only_replay_passed']) or d.get('final_test_opened',True):raise ValueError('Complete factorial and final parent checks required')
    path=ROOT/'scripts/score_frozen_contender_tournament.py';s=path.read_text()
    old="'All-word F1','StrictF1'";new="'All-word F1','WER','StrictF1'"
    v='f"{x[\'f1_words\']:.5f}",f"{x[\'f1_content\']:.5f}"';replacement='f"{x[\'f1_words\']:.5f}",f"{x[\'wer\']:.5f}",f"{x[\'f1_content\']:.5f}"'
    if s.count(old)!=1 or s.count(v)!=1:raise ValueError('Original renderer changed')
    ns={'__name__':'registered_variety_comparison','__file__':str(path)};exec(compile(s.replace(old,new).replace(v,replacement),str(path),'exec'),ns)
    sys.argv=[str(path),'--manifest',str(ROOT/'experiment-manifests/NCM-186.json')];ns['main']()

if __name__=='__main__':main()
