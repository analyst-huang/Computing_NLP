#!/usr/bin/env python3
"""Supplement official errors with simple, reproducible output-format observations."""
import json
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/bfcl'))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.constants.enums import ReturnFormat
handler=QwenFCHandler("Qwen/Qwen3-1.7B",0,"Qwen/Qwen3-1.7B-FC",True)
manifest=json.loads((ROOT/'config/test_case_ids.json').read_text())
diagnostics={}
for category, ids in manifest.items():
 path=ROOT/'outputs/result/Qwen_Qwen3-1.7B-FC'/f'BFCL_v4_{category}_result.json'
 rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
 counts=Counter(); suspicious=[]
 for row in rows:
  text=row['result']
  try: calls=handler.decode_ast(text, ReturnFormat.PYTHON, False)
  except Exception: calls=[]
  marker='<tool_call>' in text or '</tool_call>' in text
  if calls: counts['at_least_one_officially_parsed_call']+=1
  elif marker:
   counts['call_marker_but_no_officially_parsed_call']+=1; suspicious.append(row['id'])
  else: counts['no_call_marker']+=1
  if text.count('<tool_call>') != text.count('</tool_call>'):
   counts['unbalanced_call_tags']+=1
  if row.get('truncated'): counts['generation_truncated']+=1
 diagnostics[category]={'counts':dict(counts),'marker_without_parse_ids':suspicious}
(ROOT/'outputs/format_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n')
for c,v in diagnostics.items(): print(c,v['counts'])
