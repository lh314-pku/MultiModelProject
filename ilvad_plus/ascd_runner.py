"""
Exact ASCD (AAAI 2026, arXiv:2506.14766) Runner on `llava-hf/llava-1.5-7b-hf` (FP16).

Ported directly from official `BroJunn/ASCD` (`ascd_utils_v3/ascd_models_v3.py`,
`contrastive_sample.py`, `experiments_v3/assets/example/*.yaml`) using the official
pre-mined LLaVA-1.5 head map (`hallucination-heads-score-map-top32-llava1.5.pt`),
so ASCD runs on the EXACT SAME backbone, prompts, datasets, max_new_tokens, and
unified evaluator as Greedy, Official ILVAD, and ILVAD++.

Algorithm (pre-softmax attention steering on the last query row `attn_weights[:, :, -1, :]`):
  - Positive branch (config 0): On the top-K text-centric heads (default K=32),
    add `pos_alpha * |vis_attn|` to all visual tokens (default pos_alpha=0.5, i.e. downscale_vis=-0.5).
  - Negative branch (config 1): On all heads of all layers, find each head's top `neg_topk` (10%)
    pre-softmax visual attention scores and subtract `neg_alpha * |vis_attn|` (default neg_alpha=1.0).
  - Contrastive decoding with APC truncation:
      cutoff = log(cd_beta) + max(logits_pos)
      cd_logits = (1 + cd_alpha) * logits_pos - cd_alpha * logits_neg
      cd_logits[logits_pos < cutoff] = -inf
"""

import os

os.environ.setdefault("DISABLE_TORCH_COMPILE", "1")

import argparse
import functools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
for _cand_dir in (Path.cwd(), _THIS_DIR / "vendor", _THIS_DIR.parent / "official", _THIS_DIR.parent / "shared"):
    if (_cand_dir / "utils.py").exists() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))


class ASCDState:
    def __init__(
        self,
        img_start: int,
        img_end: int,
        head_mask: Optional[torch.Tensor],
        pos_alpha: float = 0.5,
        neg_alpha: float = 1.0,
        neg_topk_ratio: float = 0.1,
    ):
        self.s = img_start
        self.e = img_end
        self.img_len = img_end - img_start
        self.head_mask = head_mask  # bool [L, H] or None
        self.pos_alpha = float(pos_alpha)
        self.neg_alpha = float(neg_alpha)
        self.neg_topk_ratio = float(neg_topk_ratio)
        self.branch = 0  # 0 = positive steering, 1 = negative steering


def llava_forward_ascd(
    self,
    state: ASCDState,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]

    # --- Exact ASCD Pre-Softmax Attention Steering (ascd_models_v3.py LlamaAttentionDenoiseV1) ---
    s, e = state.s, state.e
    if state.branch == 0 and state.pos_alpha != 0.0 and state.head_mask is not None:
        layer_hmask = state.head_mask[self.layer_idx]
        if layer_hmask.device != attn_weights.device:
            layer_hmask = layer_hmask.to(attn_weights.device)
        if layer_hmask.any():
            vis_attn = attn_weights[:, layer_hmask, -1, s:e]
            # Official: downscale_vis = -pos_alpha -> vis_attn -= (-pos_alpha) * |vis_attn|
            attn_weights[:, layer_hmask, -1, s:e] = vis_attn + state.pos_alpha * torch.abs(vis_attn)
    elif state.branch == 1 and state.neg_alpha != 0.0:
        vis_attn = attn_weights[:, :, -1, s:e]
        k = max(1, int(state.img_len * state.neg_topk_ratio))
        _, topk_idx = torch.topk(vis_attn, k, dim=-1)
        topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
        topk_mask.scatter_(-1, topk_idx, True)
        attn_weights[:, :, -1, s:e] = torch.where(
            topk_mask,
            vis_attn - state.neg_alpha * torch.abs(vis_attn),
            vis_attn,
        )

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    if not output_attentions:
        attn_weights = None
    return attn_output, attn_weights, past_key_value


class ASCDContext:
    def __init__(self, model, **state_kwargs):
        from utils import get_layers

        self.model = model
        self.get_layers = get_layers
        self.state_kwargs = state_kwargs
        self.original_forwards = {}
        self.state: Optional[ASCDState] = None

    def __enter__(self) -> ASCDState:
        layers = self.get_layers(self.model)
        self.state = ASCDState(**self.state_kwargs)
        for idx, layer in enumerate(layers):
            self.original_forwards[idx] = layer.self_attn.forward
            layer.self_attn.forward = functools.partial(llava_forward_ascd, layer.self_attn, self.state)
        return self.state

    def __exit__(self, exc_type, exc_val, exc_tb):
        for idx, layer in enumerate(self.get_layers(self.model)):
            if idx in self.original_forwards:
                layer.self_attn.forward = self.original_forwards[idx]
        self.original_forwards.clear()
        self.state = None
        return False


def load_head_mask(score_map_path: str, topk: int = 32) -> torch.Tensor:
    mat = torch.load(score_map_path, map_location="cpu")
    if mat.dtype == torch.bool:
        return mat
    flat = mat.view(-1)
    _, idx = torch.topk(flat, k=topk, largest=True, sorted=False)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[idx] = True
    return mask.view(mat.size())


@torch.inference_mode()
def generate_ascd(
    model,
    inputs: Dict[str, torch.Tensor],
    ctx: ASCDContext,
    max_new_tokens: int,
    eos_token_id: int,
    cd_alpha: float = 1.0,
    cd_beta: float = 0.1,
) -> Tuple[torch.Tensor, int]:
    generated = inputs["input_ids"].clone()
    attn_mask = inputs["attention_mask"].clone()
    pkv_pos = None
    pkv_neg = None
    next_tok = None
    steps = 0

    with ctx as state:
        for step in range(max_new_tokens):
            steps += 1
            # Branch 0: positive steering
            state.branch = 0
            if step == 0:
                out_pos = model(**inputs, use_cache=True, return_dict=True)
            else:
                out_pos = model(
                    input_ids=next_tok,
                    attention_mask=attn_mask,
                    past_key_values=pkv_pos,
                    use_cache=True,
                    return_dict=True,
                )
            pkv_pos = out_pos.past_key_values
            logits_pos = out_pos.logits[:, -1, :].float()

            # Branch 1: negative steering
            state.branch = 1
            if step == 0:
                out_neg = model(**inputs, use_cache=True, return_dict=True)
            else:
                out_neg = model(
                    input_ids=next_tok,
                    attention_mask=attn_mask,
                    past_key_values=pkv_neg,
                    use_cache=True,
                    return_dict=True,
                )
            pkv_neg = out_neg.past_key_values
            logits_neg = out_neg.logits[:, -1, :].float()

            # Exact ASCD contrastive_sample.py lines 768-772
            cutoff = math.log(cd_beta) + logits_pos.max(dim=-1, keepdim=True).values
            diffs = (1.0 + cd_alpha) * logits_pos - cd_alpha * logits_neg
            cd_logits = diffs.masked_fill(logits_pos < cutoff, -float("inf"))

            next_tok = torch.argmax(cd_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=-1)
            ones = torch.ones((1, 1), dtype=attn_mask.dtype, device=attn_mask.device)
            attn_mask = torch.cat([attn_mask, ones], dim=-1)

            if next_tok.item() == eos_token_id:
                break

    return generated, steps


def main():
    p = argparse.ArgumentParser(description="Exact ASCD (AAAI 2026) Runner on LLaVA-1.5-7B HF")
    p.add_argument("--model_path", type=str, default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--output_dir", type=str, default="outputs_ascd")
    p.add_argument("--tag", type=str, default="ascd")
    p.add_argument("--head_map", type=str, required=True, help="Path to hallucination-heads-score-map-top32-llava1.5.pt")
    p.add_argument("--topk_heads", type=int, default=32)
    p.add_argument("--pos_alpha", type=float, default=0.5, help="0.5 official default; 0.0 = neg-steering-only ablation")
    p.add_argument("--neg_alpha", type=float, default=1.0)
    p.add_argument("--neg_topk_ratio", type=float, default=0.1)
    p.add_argument("--cd_alpha", type=float, default=1.0)
    p.add_argument("--cd_beta", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    from load_data import CHAIRBench, LLavaWild, POPE
    from utils import get_model

    device = torch.device(args.device)
    processor, model, template, ans_start, num_img_tokens, image_token_id = get_model(
        args.model_path, device, "eager"
    )
    model_name = os.path.basename(os.path.normpath(args.model_path))
    eos_id = processor.tokenizer.eos_token_id
    head_mask = load_head_mask(args.head_map, topk=args.topk_heads).to(device) if args.pos_alpha != 0.0 else None
    if head_mask is not None:
        print(f"[ASCD] Loaded head mask {tuple(head_mask.shape)}, active={int(head_mask.sum().item())}", flush=True)

    random.seed(args.seed)
    if args.dataset == "chair":
        dataset = CHAIRBench(500)
    elif args.dataset == "llava_wild":
        dataset = LLavaWild()
    else:
        dataset = POPE(subset=args.dataset)

    qids = dataset.all[: args.max_samples] if args.max_samples > 0 else dataset.all
    suffix = f"_n{args.max_samples}" if args.max_samples > 0 else ""
    out_path = os.path.join(
        args.output_dir,
        model_name,
        f"{args.dataset}_{args.seed}-{args.tag}{suffix}-{args.max_new_tokens}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.isfile(out_path) and not args.overwrite and len(open(out_path, "r", encoding="utf-8").readlines()) >= len(qids):
        print(f"[SKIP] Output already complete: {out_path}", flush=True)
        return

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    tot_steps = 0
    t_start = time.time()
    with open(out_path, "w", encoding="utf-8") as out_f:
        for qid in tqdm(qids, desc=f"{args.tag} on {args.dataset} (n={len(qids)})"):
            img, qu, gt = dataset[qid]
            prompt = template.format(question=qu)
            inputs = {k: v.to(device) for k, v in processor(text=prompt, images=img, return_tensors="pt").items()}
            img_pos = (inputs["input_ids"] == image_token_id).nonzero()
            img_start = img_pos[0, 1].item()
            n_img = num_img_tokens if num_img_tokens is not None else img_pos.shape[0]
            img_end = img_start + n_img

            ctx = ASCDContext(
                model=model,
                img_start=img_start,
                img_end=img_end,
                head_mask=head_mask,
                pos_alpha=args.pos_alpha,
                neg_alpha=args.neg_alpha,
                neg_topk_ratio=args.neg_topk_ratio,
            )
            seqs, st = generate_ascd(
                model, inputs, ctx, args.max_new_tokens, eos_id,
                cd_alpha=args.cd_alpha, cd_beta=args.cd_beta,
            )
            tot_steps += st

            gen_answer = processor.batch_decode(seqs, skip_special_tokens=True)[0]
            gen_answer = (
                gen_answer.split(ans_start)[1].strip()
                if (ans_start is not None and ans_start in gen_answer)
                else gen_answer.strip()
            )
            out_f.write(json.dumps({"question_id": qid, "text": gen_answer, "gt": gt, "question": qu}) + "\n")
            out_f.flush()

    elapsed = time.time() - t_start
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if (torch.cuda.is_available() and str(device).startswith("cuda"))
        else 0.0
    )
    meta = {
        "tag": args.tag,
        "dataset": args.dataset,
        "seed": args.seed,
        "n": len(qids),
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(tot_steps / max(elapsed, 1e-6), 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "args": vars(args),
    }
    with open(out_path.replace(".json", "_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2, ensure_ascii=False)
    print(f"DONE | {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
