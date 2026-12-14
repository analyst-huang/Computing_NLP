#!/usr/bin/env python3
"""Validate the frozen sample, then invoke the unmodified upstream BFCL scorer."""
import json
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT/'config/test_case_ids.json').read_text())
result_dir = Path(os.environ.get('BFCL_PROJECT_ROOT', ROOT/'outputs')).resolve()/'result/Qwen_Qwen3-1.7B-FC'
for category, ids in manifest.items():
    path = result_dir/f'BFCL_v4_{category}_result.json'
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    actual = [row['id'] for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != set(ids):
        raise RuntimeError(f'{category}: missing, duplicate, or unexpected IDs; refusing partial score')
env = os.environ.copy()
env['BFCL_PROJECT_ROOT'] = str(Path(os.environ.get('BFCL_PROJECT_ROOT', ROOT/'outputs')).resolve())
cmd = [sys.executable, '-m', 'bfcl_eval.eval_checker.eval_runner', '--model', 'Qwen/Qwen3-1.7B-FC', '--test-category', *manifest, '--partial-eval']
subprocess.run(cmd, cwd=ROOT, env=env, check=True)
