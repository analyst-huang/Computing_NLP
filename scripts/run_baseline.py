#!/usr/bin/env python3
"""Generate BFCL-compatible results with the upstream Qwen FC prompt/decoder.

Inference uses Transformers directly; scoring is performed separately by BFCL.
No answer keys are read by this script.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('BFCL_PROJECT_ROOT', str(ROOT / 'outputs'))
sys.path.insert(0, str(ROOT / 'third_party/bfcl'))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import load_dataset_entry

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
MODEL_DIR = ROOT / 'models/Qwen3-1.7B'
MANIFEST = ROOT / 'config/test_case_ids.json'
DATA = ROOT / 'third_party/bfcl/bfcl_eval/data'
OUTPUT = Path(os.environ['BFCL_PROJECT_ROOT']).resolve()
RESULT = OUTPUT / 'result/Qwen_Qwen3-1.7B-FC'


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    ap.add_argument('--adapter', type=Path)
    args = ap.parse_args()
    if args.adapter and OUTPUT == ROOT/'outputs':
        ap.error('Set BFCL_PROJECT_ROOT to a separate directory for adapter inference.')
    manifest = json.loads(MANIFEST.read_text())
    config = {'model': MODEL, 'revision': REVISION, 'bfcl_commit': (ROOT/'third_party/bfcl/UPSTREAM_COMMIT').read_text().strip(), 'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), 'thinking': False, 'dtype': 'bfloat16', 'decoding': 'greedy', 'max_new_tokens': args.max_new_tokens, 'batch_size': args.batch_size, 'torch': torch.__version__}
    if args.adapter:
        config['adapter_sha256'] = hashlib.sha256((args.adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
    RESULT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError('Existing run configuration differs; use a fresh output directory.')
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False)+'\n')
    handler = QwenFCHandler(MODEL, 0, MODEL+'-FC', True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, dtype=torch.bfloat16, device_map='cuda').eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for category, wanted_ids in manifest.items():
        rows = {row['id']: row for row in load_dataset_entry(category)}
        path = RESULT/f'BFCL_v4_{category}_result.json'
        completed = {x['id'] for x in read_jsonl(path)} if path.exists() else set()
        if not completed.issubset(set(wanted_ids)):
            raise ValueError('Unexpected existing result IDs')
        remaining = [rows[i] for i in wanted_ids if i not in completed]
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start:start+args.batch_size]
            # Official BFCL Qwen FC prompt, with the Qwen3 non-thinking prefix appended.
            prompts = [handler._format_prompt(row['question'][0], row['function']) + '<think>\n\n</think>\n\n' for row in batch]
            encoded = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
            if encoded.input_ids.shape[1] + args.max_new_tokens > model.config.max_position_embeddings:
                raise ValueError('Input exceeds model context window')
            begin = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            elapsed = time.monotonic()-begin
            continuations = generated[:, encoded.input_ids.shape[1]:]
            with path.open('a', encoding='utf-8') as output:
                for i, row in enumerate(batch):
                    token_ids = continuations[i].tolist()
                    if tokenizer.eos_token_id in token_ids:
                        nout = token_ids.index(tokenizer.eos_token_id)+1
                        truncated = False
                    else:
                        nout = len(token_ids)
                        truncated = nout >= args.max_new_tokens
                    response = tokenizer.decode(token_ids[:nout], skip_special_tokens=True).strip()
                    record = {'id': row['id'], 'result': response, 'input_token_count': int(encoded.attention_mask[i].sum()), 'output_token_count': nout, 'truncated': truncated, 'batch_latency_seconds': round(elapsed, 4)}
                    output.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(f'{category}: {min(start+len(batch),len(remaining))}/{len(remaining)} remaining entries generated', flush=True)
    print('Generation complete.', flush=True)

if __name__ == '__main__':
    main()
