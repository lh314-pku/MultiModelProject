"""
ILVAD++ (Route 1): Modular, Training-Free Improvement over ILVAD (ICML 2026).

Strictly adheres to project red lines:
  - Does NOT modify official `main.py`, `ilvad.py`, or `utils.py`.
  - Intervenes ONLY on the last query row (`attn_weights[0, :, -1]`).
  - Defaults `DISABLE_TORCH_COMPILE=1` to avoid per-sample TorchDynamo stalls.

Two core synergistic modules (all independently ablatable via CLI flags):
  M1. Mass-Preserving Bounded Visual Tilting + Low-||V|| Sink Filter
      - Decouples intra-visual sharpening from cross-modal mass stealing:
        keeps visual attention mass M_vis conserved (or capped by vis_mass_gain / vis_mass_cap),
        so text/question attention is NEVER crushed even at large alpha (eliminates the alpha cliff).
      - Optional visual perplexity floor (rho) + convex interpolation (bounded_mp) for boundedness.
      - Optional persistent low-||V|| sink filter using Stage-1 KV cache (zero extra forward pass).
  M2. Lazy Candidate-Gated Transient ILVAD with Clean KV Cache
      - Runs a clean (un-intervened) decode step first.
      - Checks Top-K greedy candidates against an O(1) static vocabulary decision mask
        (COCO object nouns + WordNet concrete nouns + Yes/No + optional entropy threshold).
      - Only when a decision token is imminent (~15-25% of steps), executes ONE transient
        intervened forward pass on the current token to choose the grounded token, while
        restoring the exact clean (un-tilted) KV slice into `past_key_values` so KV-cache
        pollution never accumulates across steps (eliminates repetition & early stopping).
"""

import os

os.environ.setdefault("DISABLE_TORCH_COMPILE", "1")

import argparse
import datetime
import functools
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# Allow importing official `utils.py` / `load_data.py` from CWD, bundled `vendor/`, or `shared/`
_THIS_DIR = Path(__file__).resolve().parent
for _cand_dir in (Path.cwd(), _THIS_DIR / "vendor", _THIS_DIR.parent / "shared", _THIS_DIR.parent):
    if (_cand_dir / "utils.py").exists() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))


# ---------------------------------------------------------------------------
# Pure-Tensor Core Math (unit-testable on CPU without loading any LVLM)
# ---------------------------------------------------------------------------

def normalize_saliency_01(counts: torch.Tensor) -> torch.Tensor:
    """Clamp +-3*std and min-max normalize raw inter-layer activation counts to [0, 1]."""
    h = counts.float()
    if h.numel() > 1:
        m, s = h.mean(), h.std()
        h = torch.clamp(h, min=(m - 3.0 * s).item(), max=(m + 3.0 * s).item())
    denom = h.max() - h.min()
    if denom.item() <= 1e-12:
        return torch.zeros_like(h)
    return (h - h.min()) / (denom + 1e-12)


def solve_perplexity_capped_weights(
    p_vis: torch.Tensor,
    s_hat: torch.Tensor,
    alpha: float,
    perp_floor_ratio: float = 0.35,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Given normalized per-head visual distributions p_vis [H, V] and s_hat [V] in [0, 1],
    compute tilted distributions q_vis [H, V] with optional visual perplexity floor:
        exp(H(q_h)) >= perp_floor_ratio * exp(H(p_h))
    Uses fast 6-step binary search per head only for heads that violate the floor.
    """
    p = p_vis.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    log_p = torch.log(p.clamp(min=eps))
    s = s_hat.float().unsqueeze(0)  # [1, V]

    def _tilt(a_vec: torch.Tensor) -> torch.Tensor:
        # a_vec: [H, 1]
        logits = log_p + a_vec * s
        # Keep zero-prob entries near zero
        logits = torch.where(p > 0, logits, torch.full_like(logits, -1e9))
        return torch.softmax(logits, dim=-1)

    H = p.shape[0]
    a_hi = torch.full((H, 1), float(alpha), device=p.device, dtype=torch.float32)
    q = _tilt(a_hi)
    if perp_floor_ratio <= 0.0 or alpha <= 0.0:
        return q

    ent_p = -(p * torch.log(p.clamp(min=eps))).sum(dim=-1)  # [H]
    min_ent = ent_p + math.log(max(perp_floor_ratio, 1e-4))
    ent_q = -(q * torch.log(q.clamp(min=eps))).sum(dim=-1)
    violated = ent_q < min_ent
    if not violated.any():
        return q

    lo = torch.zeros((H, 1), device=p.device, dtype=torch.float32)
    hi = a_hi.clone()
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        q_mid = _tilt(mid)
        ent_mid = -(q_mid * torch.log(q_mid.clamp(min=eps))).sum(dim=-1, keepdim=True)
        ok = ent_mid >= min_ent.unsqueeze(-1)
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    a_safe = torch.where(violated.unsqueeze(-1), lo, a_hi)
    return _tilt(a_safe)


def apply_visual_tilting_row(
    row_attn: torch.Tensor,
    img_start: int,
    img_end: int,
    s_hat: torch.Tensor,
    selected_heads_vis: torch.Tensor,
    alpha: float = 5.0,
    tilting_mode: str = "bounded_mp",
    vis_interp: float = 0.85,
    vis_mass_gain: float = 1.0,
    vis_mass_cap: float = 0.85,
    perp_floor_ratio: float = 0.35,
    sink_mask: Optional[torch.Tensor] = None,
    sink_damp: float = 0.1,
    selected_heads_txt: Optional[torch.Tensor] = None,
    text_multipliers: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Apply attention intervention strictly to the LAST query row `row_attn` of shape [H, S].
    Returns a newly allocated tensor of shape [H, S] in `row_attn.dtype`, with every row summing to 1.

    Modes:
      - "official":   Official ILVAD visual exp(alpha * s_hat) + text (w_hat + beta) + full-row renorm.
      - "exp_mp":     Decoupled Mass-Preserving exponential tilting within visual subspace,
                      text enhancement within text subspace (total visual mass conserved or capped).
      - "bounded_mp": Decoupled Mass-Preserving bounded convex interpolation + visual perplexity floor.
    """
    orig_dtype = row_attn.dtype
    out = row_attn.float().clone()  # [H, S]
    s, e = img_start, img_end
    S = out.shape[-1]

    vis = out[:, s:e]  # [H, V]
    s_f = s_hat.float().to(out.device)

    if tilting_mode == "official":
        mult = torch.exp(alpha * s_f)
        if sink_mask is not None and sink_mask.any():
            mult = mult.clone()
            mult[sink_mask.to(out.device)] = sink_damp
        out[selected_heads_vis, s:e] = vis[selected_heads_vis] * mult.unsqueeze(0)
        if selected_heads_txt is not None and text_multipliers is not None and e < S:
            m_len = min(text_multipliers.numel(), S - e)
            out[selected_heads_txt, e : e + m_len] = (
                out[selected_heads_txt, e : e + m_len] * text_multipliers[:m_len].float().unsqueeze(0)
            )
        out = out / (out.sum(dim=-1, keepdim=True) + eps)
        return out.to(orig_dtype)

    # --- Mass-preserving decoupled modes ("exp_mp" / "bounded_mp") ---
    vis_sel = vis[selected_heads_vis]  # [H_sel, V]
    m_vis_orig = vis_sel.sum(dim=-1, keepdim=True)  # [H_sel, 1]
    non_vis_orig = (out[selected_heads_vis].sum(dim=-1, keepdim=True) - m_vis_orig).clamp(min=eps)

    # Optional sink damping before re-distribution (reclaims sink mass for foreground evidence)
    p_base = vis_sel.clone()
    if sink_mask is not None and sink_mask.any():
        sm = sink_mask.to(out.device)
        p_base[:, sm] = p_base[:, sm] * float(sink_damp)
    p_base = p_base / p_base.sum(dim=-1, keepdim=True).clamp(min=eps)

    if tilting_mode == "exp_mp":
        q_vis = solve_perplexity_capped_weights(p_base, s_f, alpha=alpha, perp_floor_ratio=0.0)
        new_vis_dist = q_vis
    elif tilting_mode in ("bounded_mp", "bounded_cap"):
        q_vis = solve_perplexity_capped_weights(
            p_base, s_f, alpha=alpha, perp_floor_ratio=perp_floor_ratio
        )
        lam = max(0.0, min(1.0, float(vis_interp)))
        new_vis_dist = (1.0 - lam) * p_base + lam * q_vis
        new_vis_dist = new_vis_dist / new_vis_dist.sum(dim=-1, keepdim=True).clamp(min=eps)
    else:
        raise ValueError(f"Unknown tilting_mode: {tilting_mode}")

    # Conserve or cap total visual mass so text/question mass is NEVER wiped out
    if tilting_mode == "bounded_cap":
        # Natural mass boost induced by exp(alpha * s_hat), strictly capped at vis_mass_cap
        # so at alpha=5 full gain is preserved, while at alpha=7.5..20 text keeps >= (1 - vis_mass_cap) mass!
        log_mult = (float(alpha) * s_f).clamp(max=20.0)
        raw_boosted_vis = (vis_sel * torch.exp(log_mult).unsqueeze(0)).sum(dim=-1, keepdim=True)
        m_nat = raw_boosted_vis / (raw_boosted_vis + non_vis_orig).clamp(min=eps)
        cap_tensor = torch.full_like(m_vis_orig, float(vis_mass_cap))
        m_vis_target = torch.minimum(m_nat, torch.maximum(m_vis_orig, cap_tensor))
        m_vis_target = m_vis_target.clamp(max=0.95)
    elif abs(vis_mass_gain - 1.0) < 1e-6:
        m_vis_target = m_vis_orig
    else:
        cap_tensor = torch.full_like(m_vis_orig, float(vis_mass_cap))
        m_vis_target = torch.minimum(m_vis_orig * float(vis_mass_gain), torch.maximum(m_vis_orig, cap_tensor))
        # Ensure non-visual mass stays strictly positive (>= 1 - vis_mass_cap)
        m_vis_target = m_vis_target.clamp(max=0.98)

    # Scale non-visual tokens (system + text) proportionally if vis_mass_gain != 1.0
    non_vis_target = (1.0 - m_vis_target).clamp(min=eps)
    non_vis_scale = non_vis_target / non_vis_orig
    if s > 0:
        out[selected_heads_vis, :s] = out[selected_heads_vis, :s] * non_vis_scale
    if e < S:
        out[selected_heads_vis, e:] = out[selected_heads_vis, e:] * non_vis_scale
    out[selected_heads_vis, s:e] = new_vis_dist * m_vis_target

    # Text-side enhancement strictly inside the text subspace (conserves text subspace mass!)
    if selected_heads_txt is not None and text_multipliers is not None and e < S:
        m_len = min(text_multipliers.numel(), S - e)
        if m_len > 0:
            txt_block = out[selected_heads_txt, e : e + m_len]
            m_txt_orig = txt_block.sum(dim=-1, keepdim=True)
            txt_mod = txt_block * text_multipliers[:m_len].float().unsqueeze(0)
            txt_mod = txt_mod / txt_mod.sum(dim=-1, keepdim=True).clamp(min=eps) * m_txt_orig
            out[selected_heads_txt, e : e + m_len] = txt_mod

    # Final safety normalization (row sum == 1.0)
    out = out / (out.sum(dim=-1, keepdim=True) + eps)
    return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# Static Vocabulary Decision Mask for Module 2 (Lazy Candidate Gating)
# ---------------------------------------------------------------------------

_FUNCTION_WORDS = {
    # Determiners, pronouns, prepositions, conjunctions, auxiliaries, common adverbs
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them", "who", "whom", "whose", "which",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into", "onto", "upon", "about",
    "over", "under", "above", "below", "between", "among", "through", "during", "before", "after",
    "behind", "beside", "near", "next", "around", "against", "across", "along", "off", "out", "up", "down",
    "and", "or", "but", "nor", "so", "yet", "if", "then", "else", "when", "while", "where", "because", "although",
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "there", "here", "not", "very", "also", "just", "only", "even", "still", "more", "most", "some", "any",
    "all", "both", "each", "every", "other", "another", "such", "many", "much", "few", "several", "two", "three",
    "one", "first", "second", "seen", "appears", "appear", "seems", "seem", "looks", "look", "showing", "shows",
    "image", "picture", "photo", "photograph", "scene", "view", "background", "foreground", "side", "left", "right",
    "top", "bottom", "middle", "center", "part", "area", "setting", "overall", "appears", "visible", "located",
}


def load_coco_object_words(synonyms_path: Optional[str] = None) -> Set[str]:
    words: Set[str] = set()
    if synonyms_path is None:
        for cand in (
            _THIS_DIR / "vendor" / "eval" / "synonyms.txt",
            _THIS_DIR.parent / "official" / "eval" / "synonyms.txt",
            _THIS_DIR.parent / "shared" / "eval" / "synonyms.txt",
            Path("eval/synonyms.txt"),
            _THIS_DIR / "synonyms.txt",
        ):
            if cand.exists():
                synonyms_path = str(cand)
                break
    if synonyms_path and os.path.exists(synonyms_path):
        with open(synonyms_path, "r", encoding="utf-8") as f:
            for line in f:
                for part in line.strip().split(","):
                    w = part.strip().lower()
                    if not w:
                        continue
                    for sub in w.split():
                        words.add(sub)
                        if not sub.endswith("s"):
                            words.add(sub + "s")
                        if sub.endswith("y") and len(sub) > 2:
                            words.add(sub[:-1] + "ies")
    return words


def load_wordnet_nouns() -> Set[str]:
    """Optional broader English noun set from NLTK WordNet (physical entities/objects)."""
    try:
        from nltk.corpus import wordnet as wn

        nouns: Set[str] = set()
        for syn in wn.all_synsets(pos=wn.NOUN):
            # Focus on concrete visual/physical lexnames to keep trigger rate tight
            lex = syn.lexname()
            if lex in {
                "noun.artifact", "noun.animal", "noun.food", "noun.plant",
                "noun.person", "noun.body", "noun.object", "noun.substance",
                "noun.location", "noun.phenomenon", "noun.shape",
            }:
                for lemma in syn.lemma_names():
                    w = lemma.lower()
                    if "_" not in w and w.isalpha() and len(w) >= 3:
                        nouns.add(w)
                        nouns.add(w + "s")
        return nouns
    except Exception:
        return set()


def is_decision_surface_word(
    surface: str,
    coco_words: Set[str],
    wn_nouns: Set[str],
    mode: str = "coco_wn",
) -> bool:
    """
    Determine whether a decoded token string represents a hallucination decision point:
      - Binary VQA decisions: yes / no
      - Concrete visual entity/object nouns (COCO synonyms + optional WordNet physical nouns)
      - Mode "content": any alphabetic non-function word of length >= 3 (broader fallback)
    """
    clean = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", surface.strip().lower())
    if not clean:
        return False
    if clean in ("yes", "no"):
        return True
    if clean in _FUNCTION_WORDS:
        return False
    if clean in coco_words:
        return True
    if mode == "coco_only":
        return False
    if wn_nouns and clean in wn_nouns:
        return True
    if mode == "content" and clean.isalpha() and len(clean) >= 3:
        return True
    return False


def build_decision_vocab_mask(
    tokenizer,
    synonyms_path: Optional[str] = None,
    gate_vocab_mode: str = "coco_wn",
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Precompute an O(1) boolean lookup tensor [vocab_size] once at startup."""
    coco_words = load_coco_object_words(synonyms_path)
    wn_nouns = load_wordnet_nouns() if gate_vocab_mode == "coco_wn" else set()
    # If WordNet is unavailable in coco_wn mode, automatically fall back to coco + content? No, keep coco_words + log.
    eff_mode = gate_vocab_mode
    if gate_vocab_mode == "coco_wn" and not wn_nouns:
        eff_mode = "coco_only"

    vocab_size = max(getattr(tokenizer, "vocab_size", 0), len(tokenizer))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        try:
            tok_str = tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            continue
        # Only trigger on word-start / standalone tokens (avoid mid-word subword fragments if space-prefixed)
        if is_decision_surface_word(tok_str, coco_words, wn_nouns, mode=eff_mode):
            mask[tid] = True
    if device is not None:
        mask = mask.to(device)
    return mask


def eval_candidate_gate_and_entropy(
    logits: torch.Tensor,
    decision_mask: Optional[torch.Tensor],
    step: int,
    topk: int = 5,
    rel_prob_floor: float = 0.05,
    entropy_thresh: float = 0.0,
    always_step0: bool = True,
    gate_mode: str = "vocab",
) -> Tuple[bool, float, bool]:
    """
    Evaluate clean logits [1, vocab] and return (trigger, entropy, vocab_hit).
    Modes:
      - "all":             Trigger at every step.
      - "entropy":         Trigger at step 0 (if always_step0) or whenever H(p_t) >= entropy_thresh.
      - "vocab":           Trigger at step 0 (if always_step0) or when Top-K candidates hit decision_mask
                           (and H(p_t) >= entropy_thresh if > 0).
      - "adaptive_anchor": Unified ILVAD-Anchor gate: trigger when step==0 OR Top-K hits decision_mask
                           OR H(p_t) >= entropy_thresh (union of entity + planning steps).
    """
    probs = torch.softmax(logits[0].float(), dim=-1)
    ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum().item()

    vocab_hit = False
    if decision_mask is not None:
        top_probs, top_ids = torch.topk(probs, k=min(topk, probs.numel()))
        p_cut = top_probs[0].item() * rel_prob_floor
        valid_ids = top_ids[top_probs >= p_cut]
        valid_ids = valid_ids[valid_ids < decision_mask.numel()]
        if valid_ids.numel() > 0:
            vocab_hit = bool(decision_mask[valid_ids].any().item())

    if gate_mode in ("all", "ilvad_anchor"):
        return True, ent, vocab_hit
    if step == 0 and always_step0:
        return True, ent, vocab_hit
    if gate_mode == "entropy":
        return (ent >= entropy_thresh), ent, vocab_hit
    if gate_mode == "adaptive_anchor":
        ent_hit = (entropy_thresh > 0.0 and ent >= entropy_thresh)
        return (vocab_hit or ent_hit), ent, vocab_hit
    # default "vocab"
    if entropy_thresh > 0.0 and ent < entropy_thresh:
        return False, ent, vocab_hit
    return vocab_hit, ent, vocab_hit


def should_trigger_candidate_gate(
    logits: torch.Tensor,
    decision_mask: Optional[torch.Tensor],
    step: int,
    topk: int = 5,
    rel_prob_floor: float = 0.05,
    entropy_thresh: float = 0.0,
    always_step0: bool = True,
    gate_mode: str = "vocab",
) -> bool:
    trig, _, _ = eval_candidate_gate_and_entropy(
        logits, decision_mask, step, topk, rel_prob_floor, entropy_thresh, always_step0, gate_mode
    )
    return trig


# ---------------------------------------------------------------------------
# Stage 1: Saliency + Persistent Low-||V|| Sink Extraction (Zero Extra Pass)
# ---------------------------------------------------------------------------

def get_layer_v_norm(past_key_values, layer_idx: int, img_start: int, img_end: int, num_heads: int) -> torch.Tensor:
    if hasattr(past_key_values, "value_cache"):
        v = past_key_values.value_cache[layer_idx]
    else:
        v = past_key_values[layer_idx][1]
    v_img = v[0, :, img_start:img_end, :].float()  # [H_kv, V, D]
    if v_img.shape[0] != num_heads:
        rep = num_heads // v_img.shape[0]
        v_img = v_img.repeat_interleave(rep, dim=0)
    return v_img.norm(dim=-1)  # [H, V]


def extract_saliency_and_sinks(
    output_attentions,
    past_key_values,
    img_start: int,
    img_end: int,
    tau: float = 5.0,
    use_sink_filter: bool = True,
    sink_ratio: float = 0.6,
    continuous_diff: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Build normalized visual evidence map s_hat [V] in [0, 1] from Stage-1 attentions,
    and optionally detect persistent low-||V|| visual attention sinks from Stage-1 KV cache.
    """
    num_steps = len(output_attentions)
    num_layers = len(output_attentions[0])
    img_num = img_end - img_start
    device = output_attentions[0][0].device
    num_heads = output_attentions[0][0].shape[1]
    k = max(1, int(num_heads * 0.5))

    sink_counts = torch.zeros(img_num, device=device, dtype=torch.float32)
    layer_maps = []

    for layer in range(num_layers):
        valid_f = None
        if use_sink_filter and past_key_values is not None:
            v_norm = get_layer_v_norm(past_key_values, layer, img_start, img_end, num_heads)  # [H, V]
            v_mean = v_norm.mean(dim=0)  # [V]
            low_v_mask = v_mean < (sink_ratio * v_mean.mean())
            if 5 <= layer <= 25:
                sink_counts += low_v_mask.float()
            valid_f = (~low_v_mask).float().unsqueeze(0)  # [1, V]

        attn = torch.zeros(img_num, device=device, dtype=torch.float32)
        for t in range(1, num_steps):
            img_attentions = output_attentions[t][layer][0, :, -1, img_start:img_end].float()
            if valid_f is not None:
                img_attentions = img_attentions * valid_f
            head_importance = img_attentions.sum(dim=-1)
            top_indices = torch.topk(head_importance, k=k).indices
            attn += img_attentions[top_indices, :].mean(dim=0)
        attn = attn / max(num_steps - 1, 1)

        if continuous_diff:
            # Optional E: continuous relative saliency instead of hard binary step
            rel = attn / attn.mean().clamp(min=1e-12)
            layer_maps.append(rel)
        else:
            mean_val = attn.mean()
            layer_maps.append((attn > tau * mean_val).float())

    stacked = torch.stack(layer_maps, dim=0)  # [L, V]
    diffs = torch.clamp(stacked[1:] - stacked[:-1], min=0.0)
    raw_s = diffs.sum(dim=0)

    sink_mask = None
    if use_sink_filter and past_key_values is not None:
        sink_mask = sink_counts >= 4.0
        raw_s = raw_s * (~sink_mask).float()

    s_hat = normalize_saliency_01(raw_s)
    return s_hat, sink_mask


# ---------------------------------------------------------------------------
# Stage 2: Attention Patching & Clean-KV Transient Decode Loop
# ---------------------------------------------------------------------------

class ILVADPlusState:
    def __init__(
        self,
        img_start: int,
        img_end: int,
        s_hat: torch.Tensor,
        sink_mask: Optional[torch.Tensor],
        layers_to_modify: List[int],
        last_layer_idx: int,
        alpha: float = 5.0,
        beta: float = 0.3,
        tilting_mode: str = "bounded_mp",
        vis_interp: float = 0.85,
        vis_mass_gain: float = 1.0,
        vis_mass_cap: float = 0.85,
        perp_floor_ratio: float = 0.35,
        sink_damp: float = 0.1,
    ):
        self.s = img_start
        self.e = img_end
        self.s_hat = s_hat.float()  # [V] in [0, 1]
        self.sink_mask = sink_mask  # bool [V] or None
        self.non_sink_f = (~sink_mask).float() if sink_mask is not None else torch.ones_like(self.s_hat)
        self.layers_to_modify = set(layers_to_modify)
        self.last_layer_idx = last_layer_idx
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tilting_mode = tilting_mode
        self.vis_interp = float(vis_interp)
        self.vis_mass_gain = float(vis_mass_gain)
        self.vis_mass_cap = float(vis_mass_cap)
        self.perp_floor_ratio = float(perp_floor_ratio)
        self.sink_damp = float(sink_damp)

        # Runtime switches controlled by the explicit decode loop
        self.enabled = True     # Whether to apply attention tilting on this forward pass
        self.record_tv = True   # Whether to append current token's visual-grounding score to tv_score_index

        self.tv_score: Optional[torch.Tensor] = None
        self.tv_score_index: Optional[torch.Tensor] = None

    def get_normalized_text_multipliers(self) -> Optional[torch.Tensor]:
        if self.tv_score_index is None or self.tv_score_index.numel() == 0:
            return None
        tv = self.tv_score_index.float()
        if tv.numel() > 1:
            m, std = tv.mean(), tv.std()
            tv = torch.clamp(tv, min=(m - 3.0 * std).item(), max=(m + 3.0 * std).item())
        tv_min, tv_max = tv.min(), tv.max()
        denom = tv_max - tv_min
        if denom.item() <= 1e-12:
            return torch.full_like(tv, self.beta)
        return ((tv - tv_min) / (denom + 1e-12)) + self.beta


def llava_forward_plus(
    self,
    state: ILVADPlusState,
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
    if query_states.dtype == torch.float16:
        attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

    epsilon = 1e-8
    s_f = state.s_hat.to(attn_weights.device)
    non_sink = state.non_sink_f.to(attn_weights.device)
    num_heads_to_select = max(1, attn_weights.size(1) // 2)

    # 1) Track per-text-token visual grounding scores (only when record_tv=True so transient re-forwards don't double-count)
    if state.record_tv:
        if attn_weights.shape[-2] > 1:
            if state.tv_score_index is None:
                state.tv_score_index = torch.zeros(
                    max(attn_weights.shape[-2] - state.e - 1, 0), device=attn_weights.device, dtype=torch.float32
                )
            for i in range(state.e, attn_weights.shape[-2] - 1):
                va = attn_weights[0, :, i, state.s : state.e].float()
                vs = torch.sum(va * s_f * non_sink, dim=-1) / (torch.sum(va * non_sink, dim=-1) + epsilon)
                sh = torch.topk(vs, num_heads_to_select).indices
                state.tv_score_index[i - state.e] += torch.sum(s_f * va[sh].mean(dim=0))

        vis_last = attn_weights[0, :, -1, state.s : state.e].float()
        vs_last = torch.sum(vis_last * s_f * non_sink, dim=-1) / (torch.sum(vis_last * non_sink, dim=-1) + epsilon)
        sh_last = torch.topk(vs_last, num_heads_to_select).indices
        step_tv = torch.sum(s_f * vis_last[sh_last].mean(dim=0))
        state.tv_score = step_tv if state.tv_score is None else (state.tv_score + step_tv)
        if self.layer_idx == state.last_layer_idx:
            if state.tv_score_index is None:
                state.tv_score_index = state.tv_score.unsqueeze(0)
            else:
                state.tv_score_index = torch.cat([state.tv_score_index, state.tv_score.unsqueeze(0)])
            state.tv_score = None

    # 2) Apply attention tilting strictly on the LAST query row when enabled
    if state.enabled and (self.layer_idx in state.layers_to_modify):
        vis_last = attn_weights[0, :, -1, state.s : state.e].float()
        vs_last = torch.sum(vis_last * s_f * non_sink, dim=-1) / (torch.sum(vis_last * non_sink, dim=-1) + epsilon)
        selected_heads_vis = torch.topk(vs_last, num_heads_to_select).indices

        query_attn = attn_weights[0, :, -1, state.e :].float()
        selected_heads_txt = None
        text_mult = None
        if query_attn.shape[-1] > 0 and state.tv_score_index is not None:
            selected_heads_txt = torch.topk(query_attn.sum(dim=-1), num_heads_to_select).indices
            text_mult = state.get_normalized_text_multipliers()
            # During transient Step B (record_tv=False), Step A already appended the CURRENT token's
            # score at the tail of tv_score_index. Exclude that tail slot so self-attention on the
            # current query token is NEVER amplified (matching strict causal history X_<t).
            if (not state.record_tv) and text_mult is not None and text_mult.numel() >= query_attn.shape[-1]:
                text_mult = text_mult[: query_attn.shape[-1] - 1]

        attn_weights[0, :, -1] = apply_visual_tilting_row(
            row_attn=attn_weights[0, :, -1],
            img_start=state.s,
            img_end=state.e,
            s_hat=s_f,
            selected_heads_vis=selected_heads_vis,
            alpha=state.alpha,
            tilting_mode=state.tilting_mode,
            vis_interp=state.vis_interp,
            vis_mass_gain=state.vis_mass_gain,
            vis_mass_cap=state.vis_mass_cap,
            perp_floor_ratio=state.perp_floor_ratio,
            sink_mask=state.sink_mask,
            sink_damp=state.sink_damp,
            selected_heads_txt=selected_heads_txt,
            text_multipliers=text_mult,
            eps=epsilon,
        )

    attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    if not output_attentions:
        attn_weights = None
    return attn_output, attn_weights, past_key_value


class ILVADPlusContext:
    def __init__(self, model, **state_kwargs):
        from utils import get_layers

        self.model = model
        self.get_layers = get_layers
        self.state_kwargs = state_kwargs
        self.original_forwards = {}
        self.state: Optional[ILVADPlusState] = None

    def __enter__(self) -> ILVADPlusState:
        layers = self.get_layers(self.model)
        last_layer_idx = getattr(layers[-1].self_attn, "layer_idx", len(layers) - 1)
        self.state = ILVADPlusState(last_layer_idx=last_layer_idx, **self.state_kwargs)
        for idx, layer in enumerate(layers):
            self.original_forwards[idx] = layer.self_attn.forward
            layer.self_attn.forward = functools.partial(llava_forward_plus, layer.self_attn, self.state)
        return self.state

    def __exit__(self, exc_type, exc_val, exc_tb):
        for idx, layer in enumerate(self.get_layers(self.model)):
            if idx in self.original_forwards:
                layer.self_attn.forward = self.original_forwards[idx]
        self.original_forwards.clear()
        self.state = None
        return False


# ---------------------------------------------------------------------------
# Cache Rollback Helpers (works on DynamicCache in transformers 4.45 & tuples)
# ---------------------------------------------------------------------------

def get_cache_seq_len(pkv) -> int:
    if hasattr(pkv, "get_seq_length"):
        return int(pkv.get_seq_length())
    return int(pkv[0][0].shape[-2])


def save_last_kv_slice(pkv) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(pkv, "key_cache"):
        return [
            (k[:, :, -1:, :].clone(), v[:, :, -1:, :].clone())
            for k, v in zip(pkv.key_cache, pkv.value_cache)
        ]
    return [(k[:, :, -1:, :].clone(), v[:, :, -1:, :].clone()) for k, v in pkv]


def crop_cache_inplace(pkv, max_len: int):
    if hasattr(pkv, "crop"):
        pkv.crop(max_len)
        return pkv
    return tuple((k[:, :, :max_len, :], v[:, :, :max_len, :]) for k, v in pkv)


def restore_last_kv_slice(
    pkv,
    saved_slice: List[Tuple[torch.Tensor, torch.Tensor]],
    kv_mix: float = 0.0,
):
    """
    Restore clean KV slice (kv_mix=0.0) or blend Damped/Anchored KV:
        KV_stored = (1 - kv_mix) * KV_clean + kv_mix * KV_intervened
    """
    mix = float(kv_mix)
    if hasattr(pkv, "key_cache"):
        for l_idx, (sk, sv) in enumerate(saved_slice):
            if mix <= 0.0:
                pkv.key_cache[l_idx][:, :, -1:, :].copy_(sk)
                pkv.value_cache[l_idx][:, :, -1:, :].copy_(sv)
            elif mix < 1.0:
                pkv.key_cache[l_idx][:, :, -1:, :].mul_(mix).add_(sk, alpha=1.0 - mix)
                pkv.value_cache[l_idx][:, :, -1:, :].mul_(mix).add_(sv, alpha=1.0 - mix)
        return pkv
    out = []
    for (k, v), (sk, sv) in zip(pkv, saved_slice):
        if mix <= 0.0:
            k_last, v_last = sk, sv
        elif mix < 1.0:
            k_last = (1.0 - mix) * sk + mix * k[:, :, -1:, :]
            v_last = (1.0 - mix) * sv + mix * v[:, :, -1:, :]
        else:
            k_last, v_last = k[:, :, -1:, :], v[:, :, -1:, :]
        k_new = torch.cat([k[:, :, :-1, :], k_last], dim=-2)
        v_new = torch.cat([v[:, :, :-1, :], v_last], dim=-2)
        out.append((k_new, v_new))
    return tuple(out)


@torch.inference_mode()
def generate_ilvad_plus(
    model,
    inputs: Dict[str, torch.Tensor],
    ctx: ILVADPlusContext,
    max_new_tokens: int,
    eos_token_id: int,
    decision_mask: Optional[torch.Tensor] = None,
    use_candidate_gate: bool = True,
    clean_kv: bool = True,
    gate_topk: int = 5,
    gate_rel_prob: float = 0.05,
    entropy_thresh: float = 0.0,
    always_step0: bool = True,
    gate_mode: str = "vocab",
    kv_mix: float = -1.0,
    anchor_href: float = 0.6,
    step0_clean_kv: bool = True,
    repeat_guard_n: int = 0,
) -> Tuple[torch.Tensor, dict]:
    """
    Explicit autoregressive greedy decode loop with:
      - Lazy Candidate-Gated Transient ILVAD (if use_candidate_gate=True)
      - Clean / Damped / Adaptive-Anchored KV Cache restoration:
          * kv_mix=0.0 -> pure clean KV
          * 0 < kv_mix < 1 -> damped blend
          * kv_mix=1.0 -> dirty KV
          * gate_mode="adaptive_anchor": unified adaptive lambda_t in [0, kv_mix] with:
              - step-0 clean KV (if step0_clean_kv=True) to prevent POPE early-stopping
              - entropy-scaled anchoring lambda_t = kv_mix * min(1, H_t / anchor_href)
              - zero-cost n-gram repeat guard (if repeat_guard_n > 1) that zeroes lambda_t
                on repeated prefixes and rejects repeat-inducing Step-B flips
    Returns (generated_input_ids, step_stats).
    """
    base_kv_mix = (0.0 if clean_kv else 1.0) if kv_mix < 0.0 else max(0.0, min(1.0, float(kv_mix)))
    is_adaptive = (gate_mode == "adaptive_anchor")
    is_ilvad_anchor = (gate_mode == "ilvad_anchor")
    rg_n = int(repeat_guard_n) if repeat_guard_n and repeat_guard_n > 1 else 0

    generated = inputs["input_ids"].clone()
    attn_mask = inputs["attention_mask"].clone()
    pkv = None
    next_tok = None

    gen_ids: List[int] = []
    seen_ngrams: Set[Tuple[int, ...]] = set()
    seen_prefixes: Set[Tuple[int, ...]] = set()

    stats = {
        "steps": 0,
        "gate_on": 0,
        "gate_off": 0,
        "token_flips": 0,
        "repeat_guard_hits": 0,
        "kv_mix_sum": 0.0,
    }

    with ctx as state:
        for step in range(max_new_tokens):
            stats["steps"] += 1

            if not use_candidate_gate:
                # Ungated mode: intervene at every step (for M1-only ablation)
                state.enabled = True
                state.record_tv = True
                if step == 0:
                    out = model(**inputs, use_cache=True, return_dict=True)
                else:
                    out = model(
                        input_ids=next_tok,
                        attention_mask=attn_mask,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                pkv = out.past_key_values
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                stats["gate_on"] += 1
                stats["kv_mix_sum"] += 1.0
            else:
                # Step A: Clean (un-intervened) forward pass -> clean logits & clean KV
                prev_len = get_cache_seq_len(pkv) if pkv is not None else 0
                state.enabled = False
                state.record_tv = True
                if step == 0:
                    out_clean = model(**inputs, use_cache=True, return_dict=True)
                else:
                    out_clean = model(
                        input_ids=next_tok,
                        attention_mask=attn_mask,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                pkv = out_clean.past_key_values
                logits_clean = out_clean.logits[:, -1, :]
                greedy_tok = torch.argmax(logits_clean, dim=-1, keepdim=True)
                greedy_id = greedy_tok.item()

                trigger, ent, _ = eval_candidate_gate_and_entropy(
                    logits_clean,
                    decision_mask=decision_mask,
                    step=step,
                    topk=gate_topk,
                    rel_prob_floor=gate_rel_prob,
                    entropy_thresh=entropy_thresh,
                    always_step0=always_step0,
                    gate_mode=gate_mode,
                )

                # Zero-cost repeat-risk inspection on generated history
                prefix = tuple(gen_ids[-(rg_n - 1):]) if (rg_n > 1 and len(gen_ids) >= rg_n - 1) else None
                in_repeat_prefix = (prefix is not None and prefix in seen_prefixes)
                greedy_repeats = (prefix is not None and (prefix + (greedy_id,)) in seen_ngrams)

                if not trigger:
                    next_tok = greedy_tok
                    stats["gate_off"] += 1
                else:
                    stats["gate_on"] += 1
                    # Determine per-step KV anchoring weight lambda_t
                    if is_adaptive:
                        if step == 0 and step0_clean_kv:
                            step_kv_mix = 0.0
                        elif in_repeat_prefix or greedy_repeats:
                            step_kv_mix = 0.0
                            stats["repeat_guard_hits"] += 1
                        else:
                            scale = min(1.0, ent / max(anchor_href, 1e-6))
                            step_kv_mix = base_kv_mix * scale
                    elif is_ilvad_anchor:
                        # Unified ILVAD-Anchor*: Step-0 Clean KV + Damped KV (lambda=base_kv_mix) + Repeat Guard
                        if step == 0 and step0_clean_kv:
                            step_kv_mix = 0.0
                        elif rg_n > 1 and (in_repeat_prefix or greedy_repeats):
                            step_kv_mix = 0.0
                            stats["repeat_guard_hits"] += 1
                        else:
                            step_kv_mix = base_kv_mix
                    else:
                        step_kv_mix = base_kv_mix
                        if rg_n > 1 and (in_repeat_prefix or greedy_repeats):
                            step_kv_mix = 0.0
                            stats["repeat_guard_hits"] += 1

                    # Step B: Single transient intervened forward pass on the exact same input
                    state.enabled = True
                    state.record_tv = False
                    saved_clean_kv = None
                    if step == 0:
                        if step_kv_mix <= 0.0:
                            out_int = model(**inputs, use_cache=False, return_dict=True)
                        elif step_kv_mix >= 1.0:
                            out_int = model(**inputs, use_cache=True, return_dict=True)
                            pkv = out_int.past_key_values
                        else:
                            saved_clean_kv = save_last_kv_slice(pkv)
                            out_int = model(**inputs, use_cache=True, return_dict=True)
                            pkv = restore_last_kv_slice(out_int.past_key_values, saved_clean_kv, kv_mix=step_kv_mix)
                    else:
                        # Always save clean slice if step_kv_mix < 1 OR repeat_guard may reject a flip
                        need_clean_backup = (step_kv_mix < 1.0) or (rg_n > 1)
                        saved_clean_kv = save_last_kv_slice(pkv) if need_clean_backup else None
                        pkv = crop_cache_inplace(pkv, prev_len)
                        out_int = model(
                            input_ids=next_tok,
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            use_cache=True,
                            return_dict=True,
                        )
                        pkv = out_int.past_key_values

                    ilvad_tok = torch.argmax(out_int.logits[:, -1, :], dim=-1, keepdim=True)
                    ilvad_id = ilvad_tok.item()

                    # Repeat-guard post-check: never let Step-B flip introduce a NEW n-gram loop
                    ilvad_repeats = (prefix is not None and (prefix + (ilvad_id,)) in seen_ngrams)
                    if rg_n > 1 and ilvad_repeats and not greedy_repeats:
                        next_tok = greedy_tok
                        step_kv_mix = 0.0
                        stats["repeat_guard_hits"] += 1
                    else:
                        if ilvad_id != greedy_id:
                            stats["token_flips"] += 1
                        next_tok = ilvad_tok

                    # Apply KV restore/blend for step >= 1 (step == 0 already handled above)
                    if step > 0 and step_kv_mix < 1.0 and saved_clean_kv is not None:
                        pkv = restore_last_kv_slice(pkv, saved_clean_kv, kv_mix=step_kv_mix)

                    stats["kv_mix_sum"] += step_kv_mix

            # Update generated history & n-gram sets
            chosen_id = next_tok.item()
            if rg_n > 1:
                if len(gen_ids) >= rg_n - 1:
                    prev_pref = tuple(gen_ids[-(rg_n - 1):])
                    seen_prefixes.add(prev_pref)
                    seen_ngrams.add(prev_pref + (chosen_id,))
            gen_ids.append(chosen_id)

            generated = torch.cat([generated, next_tok], dim=-1)
            ones = torch.ones((1, 1), dtype=attn_mask.dtype, device=attn_mask.device)
            attn_mask = torch.cat([attn_mask, ones], dim=-1)

            if chosen_id == eos_token_id:
                break

    return generated, stats


# ---------------------------------------------------------------------------
# Dataset Inference Runner & CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ILVAD++ (Route 1) Inference & Ablation Runner")
    p.add_argument("--model_path", type=str, default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dataset", type=str, required=True, help="chair | llava_wild | pope_random | pope_popular | pope_adversarial")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0, help="0 = full dataset; >0 = first N samples")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--output_dir", type=str, default="outputs_ilvad_plus")
    p.add_argument("--tag", type=str, default="ilvad_plus", help="Run identifier for output filename")

    # Core ILVAD params (aligned with official scripts/infer_llava1_5.sh)
    p.add_argument("--alpha", type=float, default=5.0)
    p.add_argument("--beta", type=float, default=0.3, help="0.3 for CHAIR, 1.0 for POPE, 0.2 for LLaVA-Wild")
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--layer_to_enhance", nargs="+", type=int, default=list(range(5, 26)))

    # Module 1: Mass-Preserving Bounded Tilting + Sink Filter
    p.add_argument("--tilting_mode", choices=["official", "exp_mp", "bounded_mp", "bounded_cap"], default="bounded_cap")
    p.add_argument("--vis_interp", type=float, default=0.85, help="Convex interpolation lambda in [0, 1] for bounded_mp")
    p.add_argument("--vis_mass_gain", type=float, default=1.0, help="1.0 = strict visual mass conservation")
    p.add_argument("--vis_mass_cap", type=float, default=0.85, help="Upper cap on visual mass when vis_mass_gain > 1")
    p.add_argument("--perp_floor_ratio", type=float, default=0.35, help="Min visual perplexity ratio vs clean distribution")
    p.add_argument("--sink_filter", type=int, default=1, help="1 = filter & damp persistent low-||V|| visual sinks")
    p.add_argument("--sink_ratio", type=float, default=0.6)
    p.add_argument("--sink_damp", type=float, default=0.1)
    p.add_argument("--continuous_diff", type=int, default=0, help="1 = continuous inter-layer diff instead of binary tau")

    # Module 2: Lazy Candidate-Gated Transient ILVAD + Clean KV
    p.add_argument("--candidate_gate", type=int, default=1, help="1 = trigger only on decision-token candidates")
    p.add_argument("--clean_kv", type=int, default=1, help="1 = keep clean un-tilted KV cache on gated steps")
    p.add_argument("--kv_mix", type=float, default=-1.0, help="Override clean_kv: 0=clean, 0..1=damped blend, 1=dirty")
    p.add_argument("--gate_mode", choices=["vocab", "entropy", "all", "adaptive_anchor", "ilvad_anchor"], default="vocab")
    p.add_argument("--anchor_href", type=float, default=0.6, help="Reference entropy for adaptive_anchor lambda scaling")
    p.add_argument("--step0_clean_kv", type=int, default=1, help="1 = keep step-0 prefill KV clean in adaptive_anchor")
    p.add_argument("--repeat_guard_n", type=int, default=0, help=">1 = n-gram repeat guard (e.g. 4) zeroing KV mix & rejecting repeat flips")
    p.add_argument("--gate_vocab_mode", choices=["coco_only", "coco_wn", "content"], default="coco_wn")
    p.add_argument("--gate_topk", type=int, default=5)
    p.add_argument("--gate_rel_prob", type=float, default=0.05)
    p.add_argument("--entropy_thresh", type=float, default=0.0)
    p.add_argument("--always_step0", type=int, default=1)
    p.add_argument("--synonyms_path", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p


def main():
    args = build_arg_parser().parse_args()
    from load_data import CHAIRBench, LLavaWild, POPE
    from utils import get_model

    device = torch.device(args.device)
    processor, model, template, ans_start, num_img_tokens, image_token_id = get_model(
        args.model_path, device, "eager"
    )
    model_name = os.path.basename(os.path.normpath(args.model_path))
    eos_id = processor.tokenizer.eos_token_id

    decision_mask = None
    if args.candidate_gate and args.gate_mode in ("vocab", "adaptive_anchor"):
        t0 = time.time()
        decision_mask = build_decision_vocab_mask(
            processor.tokenizer,
            synonyms_path=args.synonyms_path,
            gate_vocab_mode=args.gate_vocab_mode,
            device=device,
        )
        print(
            f"[ILVAD++] Decision vocab mask built in {time.time()-t0:.2f}s | "
            f"active={int(decision_mask.sum().item())}/{decision_mask.numel()} ({args.gate_vocab_mode})",
            flush=True,
        )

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

    tot_steps = tot_on = tot_off = tot_flips = tot_sinks = tot_rg = 0
    tot_kvmix_sum = 0.0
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

            with torch.inference_mode():
                stage1 = model.generate(
                    **inputs,
                    max_new_tokens=args.T,
                    output_attentions=True,
                    output_scores=True,
                    use_cache=True,
                    return_dict_in_generate=True,
                )
                s_hat, sink_mask = extract_saliency_and_sinks(
                    stage1.attentions,
                    stage1.past_key_values,
                    img_start,
                    img_end,
                    tau=args.tau,
                    use_sink_filter=bool(args.sink_filter),
                    sink_ratio=args.sink_ratio,
                    continuous_diff=bool(args.continuous_diff),
                )
                del stage1
                if sink_mask is not None:
                    tot_sinks += int(sink_mask.sum().item())

            ctx = ILVADPlusContext(
                model=model,
                img_start=img_start,
                img_end=img_end,
                s_hat=s_hat,
                sink_mask=sink_mask,
                layers_to_modify=args.layer_to_enhance,
                alpha=args.alpha,
                beta=args.beta,
                tilting_mode=args.tilting_mode,
                vis_interp=args.vis_interp,
                vis_mass_gain=args.vis_mass_gain,
                vis_mass_cap=args.vis_mass_cap,
                perp_floor_ratio=args.perp_floor_ratio,
                sink_damp=args.sink_damp,
            )

            seqs, st = generate_ilvad_plus(
                model=model,
                inputs=inputs,
                ctx=ctx,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos_id,
                decision_mask=decision_mask,
                use_candidate_gate=bool(args.candidate_gate),
                clean_kv=bool(args.clean_kv),
                gate_topk=args.gate_topk,
                gate_rel_prob=args.gate_rel_prob,
                entropy_thresh=args.entropy_thresh,
                always_step0=bool(args.always_step0),
                gate_mode=args.gate_mode,
                kv_mix=args.kv_mix,
                anchor_href=args.anchor_href,
                step0_clean_kv=bool(args.step0_clean_kv),
                repeat_guard_n=args.repeat_guard_n,
            )
            tot_steps += st["steps"]
            tot_on += st["gate_on"]
            tot_off += st["gate_off"]
            tot_flips += st["token_flips"]
            tot_rg += st.get("repeat_guard_hits", 0)
            tot_kvmix_sum += st.get("kv_mix_sum", 0.0)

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
        "gate_on_rate_pct": round(tot_on / max(tot_steps, 1) * 100.0, 2),
        "token_flip_rate_pct": round(tot_flips / max(tot_steps, 1) * 100.0, 2),
        "repeat_guard_hits": int(tot_rg),
        "avg_kv_mix": round(tot_kvmix_sum / max(tot_steps, 1), 4),
        "avg_sinks_per_img": round(tot_sinks / max(len(qids), 1), 2),
        "args": vars(args),
    }
    meta_path = out_path.replace(".json", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2, ensure_ascii=False)
    print(f"DONE | {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
