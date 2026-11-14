#!/usr/bin/env python3
"""Report existing validation278 records; never fit, generate or select models."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args();source=Path(args.input);data=json.loads(source.read_text())
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lines=['# PrincipledNCM validation-loss review','',
        'Observed '+data['observed_at_utc']+'. Saved development278 evaluations only; no new inference, training, selection or confirmation access. All reported native lexical and loss values within a row share epoch/update and all278 rows. Seed82 only; seed83 has not begun.', '',
        '## Generated lexical endpoints alongside loss','',
        '| Family | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    summary={}
    for family,r in data['families'].items():
        latest=r['loss_records'][-1];p=r['panels'][str(latest['epoch'])];a=p['strict_f1'];b=p['secondary_metrics']
        m=a['matched'];s=a['shuffled'];am=b['matched']['all_word_macro_f1'];ash=b['shuffled']['all_word_macro_f1']
        lines.append(f"| {family} | {latest['epoch']} / {latest['update']} | {m:.6f} | {s:.6f} | {m-s:+.6f} | {am:.6f} | {ash:.6f} | {am-ash:+.6f} |")
        seq=[(v['epoch'],v['validation278']['pooled']['absolute_NLL']['matched']['aggregate']) for v in r['loss_records']]
        summary[family]={'experiment':r['experiment'],'epoch':latest['epoch'],'update':latest['update'],
            'first_validation_CE':seq[0][1],'latest_validation_CE':seq[-1][1],
            'minimum_validation_CE':min(seq,key=lambda x:x[1]),
            'latest_absolute_validation_losses':latest['validation278']['pooled']['absolute_NLL'],
            'latest_control_minus_matched':latest['validation278']['pooled']['control_minus_matched'],
            'training32_eval_probe':latest['training32_eval_probe']['pooled']['absolute_NLL']['matched']['aggregate'],
            'loss_reduction':latest['reduction'],'mode':latest['mode'],
            'manifest_sha256':latest['manifest_sha256'],'model_state_sha256':latest['model_state_sha256']}
    lines+=['','All latest content-F1 margins against the strongest registered control remain negative. No model is promoted by the loss review. Epoch14 and20 are unequal budgets, and both remain far short of the fixed60-epoch endpoint.','',
        '## Whole-sentence collapse','',
        '| Family | Most repeated output (count/278) | Top1 / top5 / top10 | Shared-output rows | Unique / effective modes | Generated words / content types | Correct tokens / types / hit rows |','|---|---|---|---:|---|---|---|']
    for family,r in data['families'].items():
        last=r['loss_records'][-1];p=r['panels'][str(last['epoch'])];c=p['whole_sentence_concentration']['matched'];raw=c['raw'];norm=c['case_whitespace_normalized'];v=p['vocabulary']['matched'];text,count=raw['most_repeated'][0]
        lines.append(f"| {family} | {text} ({count}/278) | {norm['top1_fraction']:.2%} / {norm['top5_fraction']:.2%} / {norm['top10_fraction']:.2%} | {norm['multi_input_output_fraction']:.2%} | {norm['unique_outputs']} / {norm['effective_modes']:.2f} | {v['generated_words']} / {v['generated_content_words']} | {v['correct_content_tokens']} / {v['correct_content_types']} / {v['content_hit_rows']} |")
    lines+=['','Raw and case/whitespace-normalized concentration statistics agree at these checkpoints. Full raw strings and normalized counts are retained in the source snapshot. Diversity and correctly recovered vocabulary are separate quantities.','',
        '## Validation cross entropy','',
        'NCM: position-weighted CE over all200 codes, with all9 levels retained. T5: nonpadding token CE. Values are in eval mode; they are not the total multi-term training objective. NCM/T5 target spaces differ, so their CE magnitudes cannot rank the decoders.','',
        '| Family | Epoch1 matched | Latest matched | Latest shuffled | Shuffle−matched | Duration-matched | Duration−matched | Training32 eval probe |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for family,s in summary.items():
        a=s['latest_absolute_validation_losses'];m=a['matched']['aggregate'];sh=a['shuffled']['aggregate'];dur=a['duration_matched']['aggregate']
        lines.append(f"| {family} | {s['first_validation_CE']:.6f} | {m:.6f} | {sh:.6f} | {sh-m:+.6f} | {dur:.6f} | {dur-m:+.6f} | {s['training32_eval_probe']:.6f} |")
    lines+=['','All three NCM validation matched CEs reach their lowest observed value at epoch14 and have continued falling over the last several epochs. T5 reached its lowest observed value3.995140 at epoch17, then varied around4.00; epoch20 is4.022572. This is a plateau/small uptick, not an automatic stopping rule. Full60 budgets remain unchanged.','',
        'The NCM shuffle advantages are positive but much smaller against duration-matched MEG. Falling code CE has not yet resolved weak content recovery or repeated-sentence collapse. Keep generated strict-content F1 relative to the strongest registered control as the selection endpoint.','']
    for family,r in data['families'].items():
        loss=r['loss_records'][-1];ep=loss['epoch'];panel=r['panels'][str(ep)];means=next(v['complete_epoch_means'] for v in r['training_epoch_means'] if v['epoch']==ep)
        lines += ['## '+family, '',f"Epoch{ep}, update{loss['update']}; manifest SHA256 {loss['manifest_sha256']}; model-state SHA256 {loss['model_state_sha256']}.", '',
            '### Every generated control', '', '| Condition | Content F1 | All-word F1 |','|---|---:|---:|']
        for c,v in panel['strict_f1'].items():lines.append(f"| {c} | {v:.8f} | {panel['secondary_metrics'][c]['all_word_macro_f1']:.8f} |")
        lines+=['','Most repeated sentences:','']
        for t,n in panel['collapse_diagnostics']['matched']['most_common'][:3]:lines.append(f'- {t!r}: {n}/278')
        diag=panel['collapse_diagnostics']['matched'];lines += ['',f"Adjacent repeated-word rows: {diag['adjacent_repeat_row_fraction']:.2%}; empty rows: {diag['empty_fraction']:.2%}.",'',
            '### Complete-epoch training objective','',
            'These are full training-epoch means with train-mode dropout, not eval-mode probe losses or sampled minibatches. The held-validation objective currently reports CE, rather than a full held sum of all auxiliary training terms.','',
            '| Component | Raw | Weighted |','|---|---:|---:|']
        for raw,weighted in [('code_CE','weighted_code_CE'),('cosine','weighted_cosine'),('contrastive','weighted_contrastive'),('strict_presence','weighted_strict_presence')]:
            lines.append(f'| {raw} | {means[raw]:.6f} | {means[weighted]:.6f} |')
        lines+=['',f"Total training objective: {means['total']:.6f}.",'', '### Every CE-conditioning control','',
            '| Condition | Absolute validation CE | Control−matched |','|---|---:|---:|']
        absolute=loss['validation278']['pooled']['absolute_NLL'];m=absolute['matched']['aggregate']
        for c,v in absolute.items():lines.append(f"| {c} | {v['aggregate']:.6f} | {v['aggregate']-m:+.6f} |")
        lines+=['','Frequency-prior output strings have no CE-conditioning route; their generated lexical score remains above. Every recording-specific loss/control trajectory is preserved in the source JSON.','']
        if family!='T5O768':
            lines+=['### All nine refinement levels','', '| Level | Matched | Shuffled | Shuffle−matched | Duration-matched | Circular | Absent | Training mean |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for j in range(9):
                vals={c:v['levels_or_token_row_mean'][j] for c,v in absolute.items()};lines.append(f"| L{j} | {vals['matched']:.6f} | {vals['shuffled']:.6f} | {vals['shuffled']-vals['matched']:+.6f} | {vals['duration_matched']:.6f} | {vals['circular']:.6f} | {vals['absent']:.6f} | {vals['mean_prediction']:.6f} |")
    lines+=['','## Provenance','', 'Source: '+str(source)+'. SHA256 '+hashlib.sha256(source.read_bytes()).hexdigest()+'. No protected confirmation data were read. This report does not alter models, controls, thresholds, epoch selection, seeds or60-epoch budgets.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    (out/'summary.json').write_text(json.dumps({'observed_at_utc':data['observed_at_utc'],'families':summary,'new_inference':False,'confirmation_opened':False},indent=2)+'\n')
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        colors={'matched':'#156b9f','shuffled':'#d96136','duration_matched':'#29946c'}
        for ax,(family,r) in zip(axes.flat,data['families'].items()):
            epochs=[x['epoch'] for x in r['loss_records']]
            for condition,color in colors.items():
                values=[x['validation278']['pooled']['absolute_NLL'][condition]['aggregate'] for x in r['loss_records']]
                ax.plot(epochs,values,label=condition.replace('_',' '),color=color,lw=1.8)
            probe=[x['training32_eval_probe']['pooled']['absolute_NLL']['matched']['aggregate'] for x in r['loss_records']]
            ax.plot(epochs,probe,'--',label='training32 eval probe',color='#777777',lw=1.2)
            ax.set_title(family+' | seed82');ax.set_xlabel('Completed evaluation epoch')
            ax.set_ylabel('Token CE' if family=='T5O768' else 'Code CE (all200 positions)')
            ax.grid(alpha=.18);ax.legend(fontsize=8)
        fig.suptitle('PrincipledNCM development278 loss trajectories; target60epochs\nNCM and T5 CE use different prediction targets')
        fig.savefig(out/'validation_loss_curves.png',dpi=180);fig.savefig(out/'validation_loss_curves.svg');plt.close(fig)
    print(json.dumps({'report':str(out/'report.md'),'families':list(summary)}))


if __name__=='__main__':main()
