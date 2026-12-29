"""Paired bootstrap: per-utterance resampling of corpus WER difference between two models."""
import json, sys, re
import numpy as np, jiwer
sys.path.insert(0, '.')
from score import normalize_text, load_manifest
a, b = sys.argv[1], sys.argv[2]
man = load_manifest()
def load(m): return {json.loads(l)['id']: json.loads(l)['hypothesis'] for l in open(f'cache/{m}.jsonl')}
ha, hb = load(a), load(b)
refkey = 'reference' if 'reference' in man[0] else [k for k in man[0] if 'transcription' in k][0]
out = {}
for sl in ('full', 'no_digits'):
    items = [r for r in man if sl == 'full' or not r['has_digits']]
    ea, eb, n = [], [], []
    for r in items:
        ref = normalize_text(r[refkey])
        for h, e in ((ha, ea), (hb, eb)):
            o = jiwer.process_words(ref, normalize_text(h.get(r['id'], '')))
            e.append(o.substitutions + o.deletions + o.insertions)
        n.append(len(ref.split()))
    ea, eb, n = map(np.array, (ea, eb, n))
    rng = np.random.default_rng(42)
    d = []
    for _ in range(10000):
        i = rng.integers(0, len(n), len(n))
        d.append((ea[i].sum() - eb[i].sum()) / n[i].sum())
    d = np.array(d)
    out[sl] = dict(n_utts=len(n), wer_a=round(ea.sum()/n.sum(), 5), wer_b=round(eb.sum()/n.sum(), 5),
                   diff=round((ea.sum()-eb.sum())/n.sum(), 5), ci95=[round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
                   p_a_not_better=float((d >= 0).mean()), utts_a_better=int((ea < eb).sum()), utts_b_better=int((eb < ea).sum()), ties=int((ea == eb).sum()))
print(json.dumps({'a': a, 'b': b, **out}, indent=1))
