"""Pinned lexical diagnostics for comparing frozen generated sentences."""
from collections import Counter
import math
import re
from .strict_content_words import strict_content_overlap_metrics
from .generation_diagnostics import edit_counts


def words(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def row_metrics(generation, reference):
    g, r = words(generation), words(reference)
    hit = sum((Counter(g) & Counter(r)).values())
    precision, recall = hit/max(1,len(g)), hit/max(1,len(r))
    f1 = 2*hit/max(1,len(g)+len(r))
    rg, rr = re.findall('[a-z0-9]+', generation.lower()), re.findall('[a-z0-9]+', reference.lower())
    rhit = sum((Counter(rg) & Counter(rr)).values())
    bp = 0. if not g else min(1., math.exp(1-len(r)/len(g)))
    distance,s,d,i = edit_counts(r,g)
    strict = strict_content_overlap_metrics([generation],[reference])['per_sample'][0]
    return {'bleu1_sentence':bp*precision,'rouge1_precision':rhit/max(1,len(rg)),
            'rouge1_recall':rhit/max(1,len(rr)),'rouge1_f1':2*rhit/max(1,len(rg)+len(rr)),
            'f1_words':f1,'f1_content':strict['f1'],'content_hit':strict['f1']>0,
            'words_hit':sum(strict['overlap_counts'].values()),'content_overlap':strict['overlap_counts'],
            'generated_words':len(g),'reference_words':len(r),'unigram_overlap':hit,
            'wer_edits':distance,'substitutions':s,'deletions':d,'insertions':i}


def aggregate(rows, indices):
    selected=[rows[i] for i in indices]
    if not selected:
        raise ValueError('Empty scoring slice')
    n=len(selected)
    g=sum(x['generated_words'] for x in selected);r=sum(x['reference_words'] for x in selected)
    hit=sum(x['unigram_overlap'] for x in selected)
    bp=0. if not g else min(1.,math.exp(1-r/g))
    result={key:sum(x[key] for x in selected)/n for key in ['bleu1_sentence','rouge1_precision','rouge1_recall','rouge1_f1','f1_words','f1_content']}
    result.update(rows=n,bleu1_corpus=bp*hit/max(1,g),rows_hit=sum(x['content_hit'] for x in selected),
                  words_hit=sum(x['words_hit'] for x in selected),
                  different_words_hit=len({w for x in selected for w in x['content_overlap']}),
                  wer=sum(x['wer_edits'] for x in selected)/max(1,r),
                  generated_words=g,reference_words=r)
    return result
