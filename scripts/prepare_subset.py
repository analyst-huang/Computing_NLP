#!/usr/bin/env python3
"""Freeze a stratified BFCL sample before running any model inference."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'third_party/bfcl/bfcl_eval/data'
CATEGORIES = ('simple_python', 'multiple', 'parallel', 'live_simple', 'live_multiple', 'irrelevance', 'live_irrelevance', 'live_relevance')
SEED = 20261115
SAMPLE_SIZE = 50
rng = random.Random(SEED)
manifest = {}
for category in CATEGORIES:
    path = DATA / f'BFCL_v4_{category}.json'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = sorted(row['id'] for row in rows)
    manifest[category] = sorted(rng.sample(ids, min(SAMPLE_SIZE, len(ids))))
output = ROOT / 'config/test_case_ids.json'
output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
print({k: len(v) for k, v in manifest.items()})
print('seed:', SEED, 'sampled without replacement from sorted IDs; categories in documented order')
