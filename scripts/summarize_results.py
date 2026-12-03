#!/usr/bin/env python3
"""Summarize official per-category scores and error labels, retaining denominators."""
import collections
import json
import math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT/'config/test_case_ids.json').read_text())
base = ROOT/'outputs'
rows = []
for category, ids in manifest.items():
    paths = list((base/'score/Qwen_Qwen3-1.7B-FC').rglob(f'BFCL_v4_{category}_score.json'))
    if len(paths)!=1: raise RuntimeError(f'Missing or duplicate score file for {category}')
    scored = [json.loads(x) for x in paths[0].read_text().splitlines() if x.strip()]
    header, errors = scored[0], scored[1:]
    outputs = [json.loads(x) for x in (base/'result/Qwen_Qwen3-1.7B-FC'/f'BFCL_v4_{category}_result.json').read_text().splitlines() if x.strip()]
    n, c = header['total_count'], header['correct_count']
    assert n==len(ids)==len(outputs) and n-c==len(errors)
    p=c/n; z=1.959963984540054
    denom=1+z*z/n; center=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    rows.append({'category':category,'correct':c,'total':n,'accuracy':p,'wilson_95':[center-half,center+half], 'truncated':sum(x.get('truncated',False) for x in outputs),'error_types':dict(collections.Counter(x.get('error_type','unknown') for x in errors))})
(base/'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
for r in rows:
    lo, hi = r['wilson_95']
    print(f"{r['category']:18} {r['correct']:2}/{r['total']:<2} {r['accuracy']:6.1%} 95% CI [{lo:.1%}, {hi:.1%}] truncated={r['truncated']} errors={r['error_types']}")
