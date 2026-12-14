"""Isolated forward-only tooling. No BFCL data, outputs, or model adapters."""
import json
import os
from pathlib import Path
from dataclasses import dataclass, field

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "wsp/work"
EVIDENCE = ROOT / "wsp/evidence"
BASE = ROOT / "models/Qwen3-1.7B"
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  BFCL_PROJECT_ROOT=str(WORK / "format"),
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
OPEN = "<tool_call>"
CLOSE = "</tool_call>"
PREFIX = "<think>\n\n</think>\n\n"
CALL_ID = 151657


def load_model(path=BASE):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    assert tok.encode(OPEN, add_special_tokens=False) == [CALL_ID]
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval().requires_grad_(False)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model, tok


def formatter():
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    return QwenFCHandler("Qwen/Qwen3-1.7B", 0, "Qwen/Qwen3-1.7B-FC", True)


@dataclass
class Case:
    uid: str
    group: str
    messages: list
    tools: list
    calls: list
    family: str = ""
    suffix: str = ""

    def prompt(self, handler):
        return handler._format_prompt(self.messages, self.tools) + PREFIX + self.suffix

    def answer(self):
        return "\n".join(OPEN + "\n" + json.dumps(c, ensure_ascii=False) +
                         "\n" + CLOSE for c in self.calls)


def xlam(kind, fname="train"):
    src = ROOT / f"models/xlam-expanded-data/{kind}-{fname}.jsonl"
    for line in src.read_text().splitlines():
        row = json.loads(line)
        tools = []
        for tool in row["tools"]:
            params = tool["parameters"]
            required = [k for k, v in params.items()
                        if v.get("required", "optional" not in str(v.get("type", "")).lower())]
            tools.append(dict(name=tool["name"], description=tool["description"],
                              parameters=dict(type="object", properties=params, required=required)))
        group = "x" + ("multi" if len(row["calls"]) > 1 else kind)
        yield Case(f"x{kind[0]}{row['source_row']}", group,
                   [dict(role="user", content=row["query"])], tools, row["calls"])


def encode(tok, texts, device="cuda"):
    return tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)


def positions(x):
    ids = x.attention_mask.long().cumsum(-1) - 1
    return ids.masked_fill(x.attention_mask.eq(0), 1)


def batches(cases, handler, tok, batch=12, max_tokens=12000):
    texts = [c.prompt(handler) for c in cases]
    lengths = [len(t) for t in tok(texts, add_special_tokens=False).input_ids]
    inds = sorted(range(len(texts)), key=lengths.__getitem__)
    remaining = []
    for i in inds:
        if remaining and (len(remaining) >= batch or (len(remaining)+1)*lengths[i] > max_tokens):
            yield remaining, encode(tok, [texts[j] for j in remaining])
            remaining = []
        remaining.append(i)
    if remaining:
        yield remaining, encode(tok, [texts[j] for j in remaining])
