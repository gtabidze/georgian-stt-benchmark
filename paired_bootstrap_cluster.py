#!/usr/bin/env python3
"""Cluster-paired bootstrap: sentence clusters resampled with replacement, corpus WER difference a - b.

Usage: paired_bootstrap_cluster.py <model_a> <model_b> [n_resamples=10000] [seed=42]
All clips of a drawn sentence cluster are included together, for both models on the same resample.
"""
import json, sys
import numpy as np, jiwer
sys.path.insert(0, '.')
from score import normalize_text, load_manifest, CLUSTER_KEY_FIELD

a, b = sys.argv[1], sys.argv[2]
n_res = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
man = load_manifest()

def load(m):
    return {json.loads(l)['id']: json.loads(l)['hypothesis'] for l in open(f'cache/{m}.jsonl') if l.strip()}

ha, hb = load(a), load(b)
out = {}
for sl in ('full', 'no_digits'):
    items = [r for r in man if sl == 'full' or not r['has_digits']]
    keys = sorted({str(r[CLUSTER_KEY_FIELD]) for r in items})
    ki = {k: i for i, k in enumerate(keys)}
    K = len(keys)
    ea = np.zeros(K); eb = np.zeros(K); n = np.zeros(K)
    ca_better = cb_better = ties = 0
    per_cluster = {}
    for r in items:
        ref = normalize_text(r['reference'])
        j = ki[str(r[CLUSTER_KEY_FIELD])]
        errs = []
        for h, e in ((ha, ea), (hb, eb)):
            o = jiwer.process_words(ref, normalize_text(h.get(r['id'], '')))
            v = o.substitutions + o.deletions + o.insertions
            e[j] += v
            errs.append(v)
        n[j] += len(ref.split())
        if errs[0] < errs[1]: ca_better += 1
        elif errs[1] < errs[0]: cb_better += 1
        else: ties += 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_res, K))
    d = (ea[idx].sum(axis=1) - eb[idx].sum(axis=1)) / n[idx].sum(axis=1)
    clusters_a_better = int((ea < eb).sum()); clusters_b_better = int((eb < ea).sum())
    out[sl] = dict(
        n_utts=len(items), n_sentence_clusters=K,
        wer_a=round(float(ea.sum() / n.sum()), 5), wer_b=round(float(eb.sum() / n.sum()), 5),
        diff=round(float((ea.sum() - eb.sum()) / n.sum()), 5),
        ci95=[round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
        p_a_not_better=float((d >= 0).mean()),
        utts_a_better=ca_better, utts_b_better=cb_better, utts_tied=ties,
        clusters_a_better=clusters_a_better, clusters_b_better=clusters_b_better,
        clusters_tied=int(K - clusters_a_better - clusters_b_better),
    )
print(json.dumps({
    'a': a, 'b': b,
    'method': 'sentence-cluster paired bootstrap: clusters (FLEURS sentence id) resampled with replacement; '
              'corpus WER difference (a - b) recomputed per resample; percentile 95% CI',
    'resamples': n_res, 'seed': seed, **out}, indent=1))
