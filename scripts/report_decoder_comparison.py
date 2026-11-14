#!/usr/bin/env python3
"""Report equal-epoch saved decoder panels, controls, collapse and recovery."""
import argparse
import hashlib
import json
from pathlib import Path


def lexical_row(name,p):
    c=p['strict_f1'];a=p['secondary_metrics']
    m,s=c['matched'],c['shuffled']
    am,ash=a['matched']['all_word_macro_f1'],a['shuffled']['all_word_macro_f1']
    return f"| {name} | {p['epoch']} / {p['update']} | {m:.6f} | {s:.6f} | {m-s:+.6f} | {am:.6f} | {ash:.6f} | {am-ash:+.6f} |"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();d=json.loads(args.input.read_text())
    common=d['latest_common_native_epoch']
    panels={name:r['profiles']['native'][str(common)] for name,r in d['families'].items()}
    if len({(p['epoch'],p['update'],p['rows']) for p in panels.values()})!=1:
        raise ValueError('Equal-epoch comparison must use the same update and population')
    columns=['| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    lines=['# NCM versus T5: current validation278 comparison','',
        'Observed '+d['observed_at_utc']+'. Seed82 only. Existing saved validation278 generations, no new inference, no final/confirmation access. Native greedy is the primary comparison; all rows and optimizer updates match within the common-epoch table. Both seeds/full60 and the registered selection/primary gates remain incomplete.','',
        '## Same training budget: native decoding','',*columns]
    lines.extend(lexical_row(name,p) for name,p in panels.items())
    content_leader=max(panels,key=lambda name:panels[name]['strict_f1']['matched']-panels[name]['strict_f1']['shuffled'])
    lines+=['',f'{content_leader} has the largest content shuffle uplift at this shared checkpoint. Read absolute matched scores and all-word operands alongside the uplift; the metrics can rank runs differently. These descriptive comparisons do not establish statistical significance or select a final winner.','',
        '## Whole-sentence collapse comes first','',
        '| Model | Most repeated raw output | Count /278 | Raw top1 /5 /10 | Normalized top1 /5 /10 | Raw / normalized shared-output rows | Raw / normalized unique | Effective modes raw / normalized |',
        '|---|---|---:|---|---|---|---|---|']
    for name,p in panels.items():
        w=p['whole_sentence_concentration']['matched'];r=w['raw'];n=w['case_whitespace_normalized'];s,count=r['most_repeated'][0]
        shares=lambda v:' / '.join(f"{v[k]:.2%}" for k in ['top1_fraction','top5_fraction','top10_fraction'])
        lines.append(f"| {name} | {s} | {count}/278 | {shares(r)} | {shares(n)} | {r['multi_input_output_fraction']:.2%} / {n['multi_input_output_fraction']:.2%} | {r['unique_outputs']} / {n['unique_outputs']} | {r['effective_modes']:.2f} / {n['effective_modes']:.2f} |")
    lines+=['','T5 has much less concentration in its leading sentences than each NCM. Its repeated-output-row fraction is still substantial. Concentration counts normalize case and whitespace while preserving punctuation; raw string statistics remain above.','',
        '| Model | Adjacent-repeat rows | Empty rows | Generated word/content types | Correct content tokens/types/hit rows |',
        '|---|---:|---:|---|---|']
    for name,p in panels.items():
        c=p['collapse_diagnostics']['matched'];v=p['vocabulary']['matched']
        lines.append(f"| {name} | {c['adjacent_repeat_row_fraction']:.2%} | {c['empty_fraction']:.2%} | {v['generated_words']} / {v['generated_content_words']} | {v['correct_content_tokens']} / {v['correct_content_types']} / {v['content_hit_rows']} |")
    lines+=['','Correct overlap counts measure the breadth of recovered vocabulary, while macro F1 also depends on precision/recall within each row. Different metrics answer different questions. Generated vocabulary is not correctly recovered vocabulary.','',
        '## Latest native checkpoints: unequal budgets','',*columns]
    latest_panels={}
    for name,r in d['families'].items():
        p=r['profiles']['native'][str(max(map(int,r['profiles']['native'])))]
        latest_panels[name]=p
        lines.append(lexical_row(name,p))
    lines+=['','Latest epochs have unequal optimization budgets and cannot replace the shared-epoch comparison. Existing O768 epochs22–23 already showed a pronounced collapse oscillation. Individual lexical peaks do not authorize early selection, stopping, or changes to the fixed60 budget.','',
        'Latest native collapse and recovery:', '',
        '| Model | Most repeated raw output (count/278) | Normalized top1 /5 /10 | Shared outputs | Unique/effective modes | Generated word/content types | Correct tokens/types/hit rows | Adjacent-repeat / empty rows |',
        '|---|---|---|---:|---|---|---|---|']
    for name,p in latest_panels.items():
        c=p['whole_sentence_concentration']['matched'];n=c['case_whitespace_normalized'];r=c['raw'];v=p['vocabulary']['matched'];z=p['collapse_diagnostics']['matched'];s,count=r['most_repeated'][0]
        shares=' / '.join(f"{n[k]:.2%}" for k in ['top1_fraction','top5_fraction','top10_fraction'])
        lines.append(f"| {name} | {s} ({count}/278) | {shares} | {n['multi_input_output_fraction']:.2%} | {n['unique_outputs']} / {n['effective_modes']:.2f} | {v['generated_words']} / {v['generated_content_words']} | {v['correct_content_tokens']} / {v['correct_content_types']} / {v['content_hit_rows']} | {z['adjacent_repeat_row_fraction']:.2%} / {z['empty_fraction']:.2%} |")
        for field in ['top1_fraction','top5_fraction','top10_fraction','multi_input_output_fraction','unique_outputs','effective_modes']:
            if r[field]!=n[field]:
                lines.append(f"Raw statistic differs for {name}/{field}: {r[field]}; normalized {n[field]}.")
    detail_panels=[(name,p) for name,p in panels.items()]
    detail_panels.extend((name+' latest',p) for name,p in latest_panels.items() if p['epoch']!=common)
    for name,p in detail_panels:
        lines+=['## '+name+f' — epoch{p["epoch"]}', '',
            'Manifest SHA256 '+p['manifest_sha256']+'; model-state SHA256 '+p['model_state_sha256']+'.',
            'Panel SHA256 '+p['sha256']+'.','',
            '| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |',
            '|---|---:|---:|---|---|']
        for control,c in p['strict_f1'].items():
            a=p['secondary_metrics'][control]['all_word_macro_f1'];v=p['vocabulary'][control]
            lines.append(f"| {control} | {c:.8f} | {a:.8f} | {v['generated_words']} / {v['generated_content_words']} | {v['correct_content_tokens']} / {v['correct_content_types']} / {v['content_hit_rows']} |")
        lines+=['',f"Strongest control: {p['worst_control']} {p['worst_control_f1']:.8f}; primary margin {p['margin']:+.8f}.",'',
                'Most repeated raw sentences (all matched outputs, count/278):','']
        for s,n in p['whole_sentence_concentration']['matched']['raw']['most_repeated']:
            lines.append(f'- {s!r}: {n}/278')
        lines+=['','Per-recording controls:','',
                '| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |',
                '|---|---|---|']
        for group,g in p['per_group'].items():
            c=g['strict_f1'];a=g['secondary_metrics']
            m,s=c['matched'],c['shuffled'];am,ash=a['matched']['all_word_macro_f1'],a['shuffled']['all_word_macro_f1']
            lines.append(f'| {group} | {m:.6f} / {s:.6f} / {m-s:+.6f} | {am:.6f} / {ash:.6f} / {am-ash:+.6f} |')
        lines.append('')
    lines+=['## Coarse12: additional inference budget','',
        'Coarse12 NCM uses twelve candidates, unlike native greedy T5. Preserve those outcomes separately; do not treat a coarse12 gain as an equal-compute native decoder win.','',*columns]
    for name,r in d['families'].items():
        p=r['profiles'].get('coarse12',{}).get(str(common))
        if p is not None:
            lines.append(lexical_row(name+' coarse12',p))
    lines+=['','## Operational state and new ablations','',
        'Snapshot queue:', '', '```',d['queue'].rstrip(),'```','']
    for name,stages in d['ablations'].items():
        lines.append(name+': '+ '; '.join(s['experiment']+' '+((s['result'] or {}).get('status','not completed')) for s in stages)+'.')
    lines+=['','A fitted capacity pass is not held-validation evidence; every full arm restarts independently. Scientific gates, both seeds,60-epoch budgets and source/manifest constraints remain unchanged. Scheduling rotates registered families, so a ready run may temporarily wait for its next slot without being crashed.','',
        '## Provenance','', 'Source '+str(args.input)+'; SHA256 '+hashlib.sha256(args.input.read_bytes()).hexdigest()+'.',
        'The complete same-row/control panels, per-recording operands, native/coarse profiles, losses and training telemetry are retained in the snapshot. Final and retrospective confirmation signals/targets/results remain closed.']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(lines)+'\n')
    print(json.dumps({'report':str(args.output),'common_epoch':common,'common_update':next(iter(panels.values()))['update']}))


if __name__=='__main__':
    main()
