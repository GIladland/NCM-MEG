"""Present unchanged NCM-186 scores; no scoring, model inference, or W&B writes."""
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'artifacts/NCM-186/result.json'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

source = json.loads(SOURCE.read_text())
assert source['status'] == 'COMPLETED_FROZEN_COMPARISON'
assert source['manifest_sha256'] == sha(ROOT / 'experiment-manifests/NCM-186.json')
assert source['final_test_opened'] is False
points = []
for name, panel in source['panels'].items():
    scores = panel['subsets']['all400']['scores']
    assert all(s['rows'] == 400 for s in scores.values())
    matched = scores['matched']
    controls = {
        condition: {
            'f1_all_words': score['f1_words'],
            'f1_content': score['f1_content'],
            'matched_minus_control_all_words': matched['f1_words'] - score['f1_words'],
            'matched_minus_control_content': matched['f1_content'] - score['f1_content'],
        }
        for condition, score in scores.items() if condition != 'matched'
    }
    points.append({
        'point': name, 'checkpoint': panel['source'],
        'matched': {
            'f1_all_words': matched['f1_words'], 'f1_content': matched['f1_content'],
            'rows_hit': matched['rows_hit'], 'words_hit': matched['words_hit'],
            'different_words_hit': matched['different_words_hit'],
        },
        'controls': controls,
    })
assert len(points) == 25
payload = {
    'recorded_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': sha(SOURCE),
    'source_manifest_sha256': source['manifest_sha256'],
    'scope': 'All25 frozen historical400 comparison points; includes two duplicate anchor replays.',
    'definition': 'Both F1 metrics are row-macro over the same400 rows. All-word F1 and ROUGE1 use different tokenization. No-MEG means absent, not training mean or frequency prior.',
    'scientific_boundary': 'Inherited-training-contaminated development diagnostics. Strict content F1 versus strongest control remains the primary endpoint.',
    'new_scoring': False, 'new_generations': 0, 'optimizer_updates': 0,
    'new_wandb_entries': 0, 'wandb_history_mutations': 0, 'final_test_opened': False,
    'points': points,
}
(OUT / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n')

body = []
for p in points:
    m = p['matched']; a = p['controls']['absent']
    row = [html.escape(p['point']), f"{m['f1_all_words']:.5f}",
           f"{a['f1_all_words']:.5f}", f"{a['matched_minus_control_all_words']:+.5f}",
           f"{m['f1_content']:.5f}", f"{a['f1_content']:.5f}",
           f"{a['matched_minus_control_content']:+.5f}"]
    body.append('<tr>' + ''.join('<td>' + s + '</td>' for s in row) + '</tr>')
details = []
for p in points:
    controls = []
    for condition, score in p['controls'].items():
        controls.append('<tr>' + ''.join('<td>' + s + '</td>' for s in [
            html.escape(condition), f"{score['f1_all_words']:.6f}",
            f"{score['matched_minus_control_all_words']:+.6f}",
            f"{score['f1_content']:.6f}", f"{score['matched_minus_control_content']:+.6f}",
        ]) + '</tr>')
    details.append('<details><summary>' + html.escape(p['point']) + '</summary><p>Saved source: ' +
                   html.escape(json.dumps(p['checkpoint'])) + '</p><table><thead><tr>' +
                   '<th>Control</th><th>All-word F1</th><th>Matched uplift</th>' +
                   '<th>Content F1</th><th>Matched uplift</th></tr></thead><tbody>' +
                   ''.join(controls) + '</tbody></table></details>')
page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paired F1 contender comparison</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#182130}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 12px;border-bottom:1px solid #dde1e8;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead{background:#eef2f7}
.scroll{overflow-x:auto}.boundary{padding:16px;background:#fff0d8;border-left:4px solid #a76900}
details{margin:16px 0}summary{cursor:pointer;font-weight:600}p{overflow-wrap:anywhere}
</style><h1>All-word and strict content-word F1</h1>
<p class="boundary">All400 rows are development-exposed. Inherited NCM-034 training contains306 of these reference sentences. These scores cannot establish unseen-sentence generalization.</p>
<p>Same25 frozen NCM-186 comparison points; two anchor replays duplicate original four-proposal results. Epoch/update labels and source hashes are retained below. This is a presentation of existing scores, not a new evaluation or latest-training-status check.</p>
<p>Both metrics are row-macro over the same400 rows, on a0–1 scale. All-word F1 retains function words; strict content F1 uses core_lexical_v1. Uplift is matched minus control. Absent MEG, training-mean prediction, and the fixed frequency-word prior are different controls. Strict content F1 versus the strongest control remains the primary endpoint.</p>
<div class="scroll"><table><thead><tr><th>Saved contender</th><th>All-word F1</th><th>No-MEG</th><th>Uplift</th><th>Content F1</th><th>No-MEG</th><th>Uplift</th></tr></thead><tbody>'''
page += ''.join(body) + '</tbody></table></div><h2>Every available control and checkpoint identity</h2>'
page += ''.join(details) + '<p>Source SHA256: ' + sha(SOURCE) + '</p></html>'
(OUT / 'report.html').write_text(page)
print(json.dumps({'points': len(points), 'source_sha256': sha(SOURCE), 'report': str(OUT/'report.html')}))
