"""Run BFCL's interaction loops with a local batched Transformers decoder."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(BFCL_PROJECT_ROOT=str(ROOT/'outputs/full'), HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_COMPLETED
from queue import Queue, Empty
from types import SimpleNamespace as NS
from run_baseline import (MODEL, MODEL_DIR, RESULT, OUTPUT, QwenFCHandler, torch,
                          AutoTokenizer, AutoModelForCausalLM)
from bfcl_eval._llm_response_generation import collect_test_cases, get_involved_test_entries
from bfcl_eval.constants.category_mapping import MULTI_TURN_CATEGORY, MEMORY_CATEGORY
from bfcl_eval.utils import sort_file_content_by_id
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import memory_vector

pending = Queue()
handler = QwenFCHandler(MODEL, 0, MODEL+'-FC', True)

def query(data):
    prompt = handler._format_prompt(data['message'], data['function']) + '<think>\n\n</think>\n\n'
    data['inference_input_log'] = {'formatted_prompt': prompt}
    future = Future()
    start = time.monotonic()
    pending.put((prompt, future))
    return future.result(), time.monotonic()-start

handler._query_prompting = query

@torch.inference_mode()
def decode(batch):
    x = tokenizer([p for p,_ in batch], padding=True, add_special_tokens=False,
                  return_tensors='pt').to(model.device)
    width = x.input_ids.shape[1]
    if width * len(batch) > 48000 and len(batch)>1:
        mid = len(batch)//2
        decode(batch[:mid])
        decode(batch[mid:])
        return
    limit = min(512, model.config.max_position_embeddings-width)
    if limit <= 0:
        raise ValueError(f'Context overflow {width}')
    out = model.generate(**x, max_new_tokens=limit, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    for (_,f),ids,n in zip(batch,out[:,width:].tolist(),x.attention_mask.sum(1).tolist()):
        if tokenizer.eos_token_id in ids:
            ids = ids[:ids.index(tokenizer.eos_token_id)+1]
        response = tokenizer.decode(ids, skip_special_tokens=True).strip()
        f.set_result(NS(choices=[NS(text=response)],usage=NS(prompt_tokens=n,completion_tokens=len(ids))))

def run():
    args = NS(result_dir=OUTPUT/'result', allow_overwrite=False, run_ids=False)
    cats, entries = get_involved_test_entries(MEMORY_CATEGORY+MULTI_TURN_CATEGORY, False)
    cases = collect_test_cases(args,MODEL+'-FC',cats,entries)
    todo = {e['id']:e for e in cases}
    active = {}
    pool = ThreadPoolExecutor(max_workers=16)
    try:
        while todo or active:
            for key,e in list(todo.items()):
                if len(active)>=16:
                    break
                if key not in active.values() and not any(d in todo for d in e.get('depends_on',[])):
                    active[pool.submit(handler.inference,e,False,True)] = key
            if not active:
                raise RuntimeError('Unresolved prerequisite')
            batch = []
            try:
                while len(batch)<min(16,len(active)):
                    batch.append(pending.get(timeout=0.015))
            except Empty:
                pass
            if batch:
                decode(batch)
            for f in list(active):
                if f.done():
                    key = active.pop(f)
                    result,meta = f.result()
                    handler.write(dict(id=key,result=result,**meta),args.result_dir)
                    del todo[key]
                    print('DONE',len(cases)-len(todo),len(cases),key,flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)  # workers may still be waiting for GPU futures
    finally:
        pool.shutdown()
    for path in RESULT.glob('*/**/*_result.json'):
        sort_file_content_by_id(path)

if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR,local_files_only=True,dtype=torch.bfloat16,device_map='cuda').eval()
    run()
