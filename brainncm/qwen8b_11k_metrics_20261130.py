"""Versioned content-v2 scoring, with unchanged legacy-v1 companion metrics."""
import copy
from train_contrastive_code_corruption import score_outputs as legacy_score
from .principled_runtime import telemetry_row as legacy_telemetry
from .content_words_relational_v2 import CONTENT_WORD_VERSION,content_overlap_metrics,content_tokens
CONTROLS=('shuffled','circular','duration_matched','absent','mean_prediction')

def score_outputs(outputs,targets,groups):
    result=legacy_score(outputs,targets,groups)
    panels=[(result,outputs,targets)]
    for group,panel in result['per_group'].items():
        ids=[i for i,g in enumerate(groups) if g==group]
        panels.append((panel,{c:[ss[i] for i in ids] for c,ss in outputs.items()},[targets[i] for i in ids]))
    for panel,oo,rr in panels:
        panel['legacy_core_lexical_v1']={k:copy.deepcopy(panel[k]) for k in ['strict_f1','strict_precision','strict_recall','margin','worst_control','worst_control_f1','vocabulary'] if k in panel}
        scores={c:content_overlap_metrics(ss,rr) for c,ss in oo.items()}
        panel['strict_f1']={c:v['f1'] for c,v in scores.items()}
        panel['strict_precision']={c:v['precision'] for c,v in scores.items()}
        panel['strict_recall']={c:v['recall'] for c,v in scores.items()}
        if 'vocabulary' in panel:
            for c,v in scores.items():
                overlaps=[r['overlap_counts'] for r in v['per_sample']]
                panel['vocabulary'][c].update(generated_content_words=len({w for t in oo[c] for w in content_tokens(t)}),correct_content_tokens=sum(sum(x.values()) for x in overlaps),correct_content_types=len({w for x in overlaps for w in x}),content_hit_rows=sum(bool(x) for x in overlaps))
        fs=panel['strict_f1'];all_controls=[c for c in fs if c!='matched'];freqworst=max(all_controls,key=fs.get)
        panel['content_v2_frequency_inclusive_margin']=fs['matched']-fs[freqworst]
        applicable=CONTROLS if len(targets)==278 else all_controls
        worst=max(applicable,key=fs.get)
        panel.update(worst_control=worst,worst_control_f1=fs[worst],margin=fs['matched']-fs[worst],content_metric_version=CONTENT_WORD_VERSION,primary_control_policy='capability_matched_epoch_selection_v2' if len(targets)==278 else 'original_fitted_capacity_all_controls',frequency_prior_role='PRIVILEGED_TRAINING_CORPUS_STATISTICS_LEXICAL_REFERENCE')
    return result

def legacy_gate_pass(after,manifest):
    if manifest['phase']=='smoke':return True
    gate=manifest['gate']
    return all(r['legacy_core_lexical_v1']['strict_f1']['matched']>=gate['F1_min'] and r['legacy_core_lexical_v1']['margin']>=gate['margin_min'] for r in after.values())

def telemetry_row(panel,epoch,update):
    output=legacy_telemetry(panel,epoch,update)
    legacy=copy.deepcopy(panel)
    for field,value in panel['legacy_core_lexical_v1'].items():legacy[field]=value
    for group,p in legacy['per_group'].items():
        for field,value in panel['per_group'][group]['legacy_core_lexical_v1'].items():p[field]=value
    for key,value in legacy_telemetry(legacy,epoch,update).items():
        if key.startswith('validation278/'):
            output[key.replace('validation278/','validation278_legacy_v1/')]=value
    return output
