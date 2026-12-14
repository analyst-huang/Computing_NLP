"""Validate full (non-search) coverage before running BFCL and exporting counts."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(BFCL_PROJECT_ROOT=str(ROOT/'outputs/full'), HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import json
import subprocess
import sys
from collections import Counter
from run_baseline import OUTPUT, MODEL, RESULT, read_jsonl, load_dataset_entry
from bfcl_eval.constants.category_mapping import SINGLE_TURN_CATEGORY, MULTI_TURN_CATEGORY, MEMORY_CATEGORY

groups = {'single': SINGLE_TURN_CATEGORY, 'multi': MULTI_TURN_CATEGORY, 'memory': MEMORY_CATEGORY}
categories = sum(groups.values(), [])
counts = {}
for cat in categories:
    files = list(RESULT.rglob(f'BFCL_v4_{cat}_result.json'))
    if cat in MEMORY_CATEGORY:
        files += list(RESULT.rglob(f'BFCL_v4_{cat}_prereq_result.json'))
    rows = [r for p in files for r in read_jsonl(p)]
    expected = load_dataset_entry(cat)
    if Counter(r['id'] for r in rows) != Counter(r['id'] for r in expected):
        raise RuntimeError(f'{cat}: invalid coverage ({len(rows)}/{len(expected)})')
    if any('traceback' in r for r in rows):
        raise RuntimeError(f'{cat}: inference exception')
    counts[cat] = sum('_prereq_' not in r['id'] for r in rows)
subprocess.run([sys.executable,'-m','bfcl_eval.eval_checker.eval_runner','--model',
                MODEL+'-FC','--test-category',*categories],check=True,cwd=ROOT)
scores = {}
lines = ['# Qwen3-1.7B · BFCL v4 本地评测', '',
         '单轮、多轮与三种记忆设置。未评测网络搜索，以下按测试实例计数，不作为排行榜总分。',
         '', '| 类别 | 正确 | 总数 | 准确率 |','|---|---:|---:|---:|']
for name,cats in groups.items():
    good = total = 0
    for cat in cats:
        path, = (OUTPUT/'score'/RESULT.name).rglob(f'BFCL_v4_{cat}_score.json')
        with path.open() as f:
            row = json.loads(next(f))
        if row['total_count'] != counts[cat]:
            raise ValueError((cat,row))
        scores[cat] = row
        good += row['correct_count']
        total += row['total_count']
        lines.append(f"| {cat} | {row['correct_count']} | {row['total_count']} | {row['accuracy']:.2%} |")
    lines.append(f'| **{name}** | **{good}** | **{total}** | **{good/total:.2%}** |')
(OUTPUT/'summary.json').write_text(json.dumps(scores,indent=2)+'\n')
(OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
