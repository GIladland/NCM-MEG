"""Publish fixed baseline reference curves and a live four-entry W&B report."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_validation_contract import validate_manifest

ENTITY='giladland-university-of-oxford'
PROJECT='Principled_BrainNCM'
IDS=['ncm095-direct60k-corrected-eval','ncm116-sherlock-moth-interleaved-s82',
     'ncm120-sherlock-moth-indicator-s82','ncm124-content-word-auxiliary-s82']
PANELS=[('f1_content','Strict content F1 — higher'),('rows_hit','Rows with content hits /400 — higher'),
        ('words_hit','Matched content-word tokens — higher'),('different_words_hit','Distinct matched content words — higher'),
        ('collapse_unique_outputs_fraction','Unique-output fraction — higher'),('collapse_effective_modes','Effective output modes — higher'),
        ('collapse_top_output_fraction','Most-common output fraction — lower'),('collapse_repetitive_rows_fraction','Adjacent-repetitive rows — lower'),
        ('wer','Word error rate — lower'),('margin_vs_strongest_control','Strict F1 margin over strongest control — higher')]
DEST=ROOT/'artifacts/NCM-125'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.expr as expr
    reference=ROOT/'artifacts/content_word_auxiliary_v1/direct_epoch44_reference.json'
    baseline=json.loads(reference.read_text());source=Path(baseline['source'])
    if sha(source)!=baseline['source_sha256']:raise ValueError('baseline source changed')
    filters='ID in '+repr(IDS)
    filter_model=expr.filters_tree_to_v2(expr.expr_to_filters(filters))
    serialized=json.dumps(filter_model)
    if not all(run in serialized for run in IDS) or '"name"' not in serialized:raise ValueError('wrong run-ID filter')
    state_path=DEST/'publication.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get('report_url'):raise FileExistsError('report already published; inspect rather than duplicate')
    manifest_path=ROOT/'experiment-manifests/NCM-125.json'
    if not manifest_path.exists():
        m={'experiment_id':'NCM-125','stage':'metric-visualization-only','campaign':'moth_baseline_comparison_v1',
           'registration_date':'2026-10-30','no_training_or_generation':True,'no_exact_generation':True,
           'test_lock_state':'LOCKED_UNAVAILABLE','artifact_root':str(DEST),
           'question':'Can MOTH or strict-word auxiliary training exceed the fixed direct epoch44 development baseline?',
           'principal_change':'Presentation only: fixed reference curves beside native canonical arm trajectories; no score/model changes.',
           'baseline_source':baseline,'run_ids':IDS,'panels':PANELS,'parents':{
               'publisher':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},
               'reference':{'path':str(reference),'sha256':sha(reference)},
               'source':{'path':str(source),'sha256':sha(source)},
               'canonical_metrics':{'path':str(ROOT/'brainncm/wandb_validation_contract.py'),'sha256':sha(ROOT/'brainncm/wandb_validation_contract.py')}},
           'wandb':{'entry_role':'disabled','reason':'No new experiment run: reuse the existing baseline comparison entry and native arm IDs.'},
           'policy':'Never put smoke/capacity curves in these panels; all400 development rows and registered controls remain unchanged.'}
        validate_manifest(m);manifest_path.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    m=json.loads(manifest_path.read_text())
    for record in m['parents'].values():
        if sha(record['path'])!=record['sha256']:raise ValueError('visualization parent changed')
    DEST.mkdir(parents=True,exist_ok=True)
    def save():state_path.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
    state.setdefault('registered_manifest_sha256',sha(manifest_path));save()
    # The completed direct series has no pending source epochs, so periodic
    # NCM-095 refreshes skip it instead of opening a concurrent baseline writer.
    sync=json.loads((ROOT/'artifacts/NCM-095/sync_state.json').read_text())
    mirrored=sync['series']['direct60k_corrected_eval']['epochs']
    if not all(str(e) in mirrored for e in range(43,51)):raise ValueError('finish direct mirror before adding reference')
    api=wandb.Api()
    old=api.run(f'{ENTITY}/{PROJECT}/{IDS[0]}')
    if old.state=='running':raise ValueError('baseline entry has an active writer')
    if not state.get('reference_published'):
        run=wandb.init(entity=ENTITY,project=PROJECT,id=IDS[0],resume='must')
        run.define_metric('epoch');run.define_metric('baseline400/*',step_metric='epoch')
        for epoch in range(1,51):
            run.log({'epoch':epoch,**{key.replace('validation400/','baseline400/'):value for key,value in baseline['metrics'].items()}})
        run.summary.update({'fixed_reference/source_epoch':44,'fixed_reference/source_sha256':baseline['source_sha256'],
                            'fixed_reference/role':'Constant benchmark curves, not a training trajectory.'})
        run.finish();state['reference_published']=True;save()
    colors=['#111827','#2563eb','#9333ea','#ea580c']
    runset=wr.Runset(entity=ENTITY,project=PROJECT,name='Direct reference + MOTH + content-word loss',filters=filters,
        run_settings={key:wr.RunSettings(color=color) for key,color in zip(IDS,colors)},
        visible_columns=['run:displayName','run:state'],lock_columns=True)
    plots=[]
    for i,(key,title) in enumerate(PANELS):
        plots.append(wr.LinePlot(title=title,x='epoch',y=['validation400/'+key,'baseline400/'+key],
            title_x='Completed training epoch',range_x=(1,50),smoothing_type='none',smoothing_factor=0,
            aggregate=False,max_runs_to_show=4,layout=wr.Layout(x=(i%2)*12,y=(i//2)*6,w=12,h=6)))
    text='''The black line is the **fixed direct epoch44 benchmark**, not a new training curve.
Blue: naturally interleaved Sherlock+MOTH. Purple: the same mixture with dataset identity.
Orange: Sherlock-only strict content-word auxiliary loss. All curves use the same400
development-exposed rows. MOTH uses the natural11315+2652 union, without50/50 sampling.
Epoch sizes differ; each full run has its registered60000-update budget. The direct reference
was observed at epoch44/update62260. These are development comparisons, not final-test evidence.

Beat **F1 .0152238614;24/400 hit rows (6%);28 matched word tokens;16 distinct matched words**,
with uniqueness at least62.5%, effective modes at least168.1872, top-output fraction at most7.25%,
and repetitive-row fraction at most41.25%. Also inspect WER and the strongest-control margin.
One metric improving does not establish a joint win. The frequency-prior control remains binding.

Each arm has one stable W&B entry across all stages and resumes. Only complete validation
epochs enter these curves. A blank arm is waiting for its gates/first full epoch; smoke results
are not plotted as model performance. The panels query live native histories automatically.
'''
    data=json.loads(source.read_text());samples=strict_content_overlap_metrics(data['outputs']['matched'],data['targets'])['per_sample']
    ranked=sorted(range(400),key=lambda i:(-samples[i]['f1'],i))
    def repeats(i):
        words=data['outputs']['matched'][i].split()
        return sum(a==b for a,b in zip(words,words[1:]))
    bad=sorted((i for i in range(400) if samples[i]['f1']==0),key=lambda i:(-repeats(i),i))[:2]
    examples='Baseline examples use two highest strict-F1 rows, two median ranks and two zero-F1 rows with most adjacent repeats; ties use original row index.\n\n'
    for label,indices in [('Good',ranked[:2]),('Medium',ranked[199:201]),('Bad',bad)]:
        for i in indices:
            examples+=f"**{label}, row{i}** — F1={samples[i]['f1']:.4f}; overlap={samples[i]['overlap_counts']}\n\nReference: {data['targets'][i]}\n\nGenerated: {data['outputs']['matched'][i]}\n\n"
    report=wr.Report(entity=ENTITY,project=PROJECT,title='MOTH and content-word loss vs direct epoch44 — Sherlock400',
        description='Live strict-content, word-hit and collapse trajectories; one entry per experiment.',width='fluid',
        blocks=[wr.MarkdownBlock(text=text),wr.PanelGrid(runsets=[runset],panels=plots),wr.MarkdownBlock(text=examples)])
    report.save()
    state['report_url']=report.url;state['published_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    loaded=wr.Report.from_url(report.url)
    grids=[b for b in loaded.blocks if isinstance(b,wr.PanelGrid)]
    if len(grids)!=1 or len(grids[0].panels)!=10:raise ValueError('saved report panel mismatch')
    if not all(run in grids[0].runsets[0].filters for run in IDS):raise ValueError('saved report lost run filter')
    rows=list(wandb.Api().run(f'{ENTITY}/{PROJECT}/{IDS[0]}').scan_history(keys=['epoch','baseline400/f1_content']))
    if len(rows)!=50 or any(row['baseline400/f1_content']!=baseline['metrics']['validation400/f1_content'] for row in rows):raise ValueError('fixed reference history mismatch')
    state['verified']={'panels':10,'run_ids':IDS,'constant_reference_points':50,'no_new_experiment_run':True};save()
    print(json.dumps(state,indent=2))

if __name__=='__main__':main()
