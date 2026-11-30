#!/usr/bin/env python3
"""
Clean, same-GPU (single idle RTX 3090) Latency & Peak VRAM benchmark on CHAIR Seed 0 (n=20).
Compares:
  1. Greedy baseline (no hook, 1 pass/tok)
  2. Official ILVAD (ungated 100%, 1 pass/tok + Stage-1 T=10)
  3. ILVAD++ Vocab+CleanKV (35% gated, clean KV)
  4. ILVAD++ All+KVMix0.5 (100% gated, damped KV)
  5. ASCD exact (AAAI 2026, 2 branches/tok)
"""
import json
import os
import random
import sys
import time

os.environ.setdefault("DISABLE_TORCH_COMPILE", "1")
sys.path.insert(0, "/home/liruixiang/ilvad/official")
sys.path.insert(0, "/home/liruixiang/ilvad/ilvad_plus")

import torch
from load_data import CHAIRBench
from utils import get_model
import ilvad_plus as ip
import ascd_runner as ar

MODEL = "/data/liruixiang/ilvad_repro/models/llava-1.5-7b-hf"
HMAP = "/home/liruixiang/ilvad/ilvad_plus/hallucination-heads-score-map-top32-llava1.5.pt"
OUT_JSON = "/data/liruixiang/ilvad_repro/outputs_ilvad_plus/latency_benchmark_gpu8_n20.json"

N = 20
MAX_NEW = 512
CHAIR_L = list(range(5, 26))

device = torch.device("cuda:0")
processor, model, template, ans_start, num_img_tokens, image_token_id = get_model(MODEL, device, "eager")
eos_id = processor.tokenizer.eos_token_id
decision_mask = ip.build_decision_vocab_mask(processor.tokenizer, gate_vocab_mode="coco_wn", device=device)
head_mask = ar.load_head_mask(HMAP, topk=32).to(device)

random.seed(0)
ds = CHAIRBench(500)
qids = ds.all[:N]

# Preload images/inputs to measure pure inference speed cleanly
samples = []
for qid in qids:
    img, qu, gt = ds[qid]
    prompt = template.format(question=qu)
    inputs = {k: v.to(device) for k, v in processor(text=prompt, images=img, return_tensors="pt").items()}
    img_pos = (inputs["input_ids"] == image_token_id).nonzero()
    img_start = img_pos[0, 1].item()
    n_img = num_img_tokens if num_img_tokens is not None else img_pos.shape[0]
    samples.append((qid, inputs, img_start, img_start + n_img))

# Warmup 1 forward pass
with torch.inference_mode():
    _ = model.generate(**samples[0][1], max_new_tokens=8, do_sample=False, use_cache=True)
torch.cuda.synchronize()

results = []

def run_bench(name, fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tot_toks = 0
    for qid, inputs, s, e in samples:
        tot_toks += fn(inputs, s, e)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    rec = {
        "method": name,
        "n": N,
        "total_tokens": tot_toks,
        "avg_tokens": round(tot_toks / N, 1),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_img": round(elapsed / N, 2),
        "tokens_per_sec": round(tot_toks / max(elapsed, 1e-6), 2),
        "peak_vram_gb": round(peak_gb, 3),
    }
    results.append(rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)

# 1. Greedy
@torch.inference_mode()
def fn_greedy(inputs, s, e):
    out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, use_cache=True)
    return int(out.shape[-1] - inputs["input_ids"].shape[-1])

# 2. Official ILVAD (ungated 100%, dirty KV, Stage-1 T=10)
@torch.inference_mode()
def fn_official(inputs, s, e):
    st1 = model.generate(**inputs, max_new_tokens=10, output_attentions=True, output_scores=True, use_cache=True, return_dict_in_generate=True)
    s_hat, sink_mask = ip.extract_saliency_and_sinks(st1.attentions, st1.past_key_values, s, e, tau=5.0, use_sink_filter=False)
    del st1
    ctx = ip.ILVADPlusContext(model=model, img_start=s, img_end=e, s_hat=s_hat, sink_mask=sink_mask, layers_to_modify=CHAIR_L, alpha=5.0, beta=0.3, tilting_mode="official")
    _, st = ip.generate_ilvad_plus(model, inputs, ctx, MAX_NEW, eos_id, use_candidate_gate=False)
    return st["steps"]

# 3. ILVAD++ Vocab+CleanKV
@torch.inference_mode()
def fn_vocab_cleankv(inputs, s, e):
    st1 = model.generate(**inputs, max_new_tokens=10, output_attentions=True, output_scores=True, use_cache=True, return_dict_in_generate=True)
    s_hat, sink_mask = ip.extract_saliency_and_sinks(st1.attentions, st1.past_key_values, s, e, tau=5.0, use_sink_filter=False)
    del st1
    ctx = ip.ILVADPlusContext(model=model, img_start=s, img_end=e, s_hat=s_hat, sink_mask=sink_mask, layers_to_modify=CHAIR_L, alpha=5.0, beta=0.3, tilting_mode="official")
    _, st = ip.generate_ilvad_plus(model, inputs, ctx, MAX_NEW, eos_id, decision_mask=decision_mask, use_candidate_gate=True, clean_kv=True, gate_mode="vocab")
    return st["steps"]

# 4. ILVAD++ Vocab+DirtyKV
@torch.inference_mode()
def fn_vocab_dirtykv(inputs, s, e):
    st1 = model.generate(**inputs, max_new_tokens=10, output_attentions=True, output_scores=True, use_cache=True, return_dict_in_generate=True)
    s_hat, sink_mask = ip.extract_saliency_and_sinks(st1.attentions, st1.past_key_values, s, e, tau=5.0, use_sink_filter=False)
    del st1
    ctx = ip.ILVADPlusContext(model=model, img_start=s, img_end=e, s_hat=s_hat, sink_mask=sink_mask, layers_to_modify=CHAIR_L, alpha=5.0, beta=0.3, tilting_mode="official")
    _, st = ip.generate_ilvad_plus(model, inputs, ctx, MAX_NEW, eos_id, decision_mask=decision_mask, use_candidate_gate=True, kv_mix=1.0, gate_mode="vocab")
    return st["steps"]

# 5. ILVAD++ All+KVMix0.5
@torch.inference_mode()
def fn_all_kvmix05(inputs, s, e):
    st1 = model.generate(**inputs, max_new_tokens=10, output_attentions=True, output_scores=True, use_cache=True, return_dict_in_generate=True)
    s_hat, sink_mask = ip.extract_saliency_and_sinks(st1.attentions, st1.past_key_values, s, e, tau=5.0, use_sink_filter=False)
    del st1
    ctx = ip.ILVADPlusContext(model=model, img_start=s, img_end=e, s_hat=s_hat, sink_mask=sink_mask, layers_to_modify=CHAIR_L, alpha=5.0, beta=0.3, tilting_mode="official")
    _, st = ip.generate_ilvad_plus(model, inputs, ctx, MAX_NEW, eos_id, use_candidate_gate=True, kv_mix=0.5, gate_mode="all")
    return st["steps"]

# 6. ASCD exact
@torch.inference_mode()
def fn_ascd(inputs, s, e):
    ctx = ar.ASCDContext(model=model, img_start=s, img_end=e, head_mask=head_mask, pos_alpha=0.5, neg_alpha=1.0, neg_topk_ratio=0.1)
    _, steps = ar.generate_ascd(model, inputs, ctx, MAX_NEW, eos_id, cd_alpha=1.0, cd_beta=0.1)
    return steps

run_bench("Greedy", fn_greedy)
run_bench("Official ILVAD", fn_official)
run_bench("ILVAD++ Vocab+CleanKV", fn_vocab_cleankv)
run_bench("ILVAD++ Vocab+DirtyKV", fn_vocab_dirtykv)
run_bench("ILVAD++ All+KVMix0.5", fn_all_kvmix05)
run_bench("ASCD (exact)", fn_ascd)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"SAVED -> {OUT_JSON}", flush=True)
