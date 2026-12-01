#!/usr/bin/env python3
"""Evaluate Final Unified ILVAD-Anchor* (U3*) across Full CHAIR n=500, POPE 3 splits, LLaVA-Wild n=60, and Latency."""
import json
import os
import sys

sys.path.insert(0, "/home/liruixiang/ilvad/ilvad_plus")
import eval_unified as ev

BASE_DIR = "/data/liruixiang/ilvad_repro/baselines_gpu/llava-1.5-7b-hf"
OUT_DIR = "/data/liruixiang/ilvad_repro/outputs_ilvad_plus/llava-1.5-7b-hf"

ce = ev.OfficialChairEvaluator(
    "/home/liruixiang/ilvad/official/eval/synonyms.txt",
    "/home/liruixiang/ilvad/official/data/coco/annotations",
)
base500 = ev.load_jsonl(f"{BASE_DIR}/chair_0-greedy-512.json")

print("=" * 124)
print("FULL CHAIR SEED 0 (n=500) — FINAL UNIFIED ILVAD-ANCHOR* (U3*) VS ALL BASELINES")
print("=" * 124)
print(
    f"{'Method':33s} {'N':>4s} {'Words':>6s} {'Rep5%':>6s} {'Trnc%':>6s} "
    f"{'CH_S↓':>6s} {'CH_I↓':>6s} {'Rec%↑':>6s} {'LM_ΔS':>7s} {'LM_p':>9s} {'Avgλ':>6s} {'RGHit':>6s} {'Tok/s':>6s}"
)
chair_cands = [
    ("Greedy (base)", f"{BASE_DIR}/chair_0-greedy-512.json"),
    ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/chair_0-p3_ascd-512.json"),
    ("Official ILVAD (ICML 2026)", f"{BASE_DIR}/chair_0-ilvad-512.json"),
    ("ILVAD++ Vocab+DirtyKV (static)", f"{OUT_DIR}/chair_0-p3_chair_vocab_dirtykv-512.json"),
    ("ILVAD++ All+KVMix0.5 (static)", f"{OUT_DIR}/chair_0-p3_chair_all_kvmix05-512.json"),
    ("U2 Adaptive-Anchor (H>=0.2)", f"{OUT_DIR}/chair_0-u2_anchor_h02-512.json"),
    ("★ ILVAD-Anchor* (U3*, λ=0.5,RG4)", f"{OUT_DIR}/chair_0-u3_star_anchor-512.json"),
]
for name, fp in chair_cands:
    if not os.path.exists(fp):
        continue
    rows = ev.load_jsonl(fp)[:500]
    if not rows:
        continue
    b_use = None if "Greedy" in name else base500[:len(rows)]
    r = ev.evaluate_chair_with_length_match(ce, rows, b_use)
    pb = r.get("paired_vs_base")
    lmd = f"{pb['perimg_lm_true_delta']:+6.2f}" if pb else "   —  "
    lmp = f"{pb['perimg_lm_mcnemar_p']:.2e}" if pb else "—"
    meta_fp = fp.replace(".json", "_meta.json")
    lam_s = rg_s = t_s = "—"
    if os.path.exists(meta_fp):
        m = json.load(open(meta_fp))
        lam_s = f"{m['avg_kv_mix']:.2f}" if "avg_kv_mix" in m else "—"
        rg_s = f"{m['repeat_guard_hits']}" if "repeat_guard_hits" in m else "—"
        t_s = f"{m.get('tokens_per_sec', 0):.1f}"
    print(
        f"{name:33s} {r['n']:4d} {r['avg_words']:6.1f} {r['rep5_pct']:6.1f} {r['trunc_pct']:6.1f} "
        f"{r['chair_s']:6.2f} {r['chair_i']:6.2f} {r['recall']:6.2f} {lmd:>7s} {lmp:>9s} {lam_s:>6s} {rg_s:>6s} {t_s:>6s}"
    )

print("\n" + "=" * 124)
print("POPE 3 SPLITS (n=500 each) — FINAL UNIFIED ILVAD-ANCHOR* (U3*)")
print("=" * 124)
print(
    f"{'Split / Method':40s} {'N':>4s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} "
    f"{'Yes%':>6s} {'Words':>6s} {'ΔAcc':>7s} {'Fix/Brk':>8s} {'p':>9s}"
)
for split in ["pope_adversarial", "pope_popular", "pope_random"]:
    bpath = f"{BASE_DIR}/{split}_0-greedy-512.json"
    cands = [
        (f"{split}: Greedy", bpath),
        (f"{split}: Official ILVAD", f"{BASE_DIR}/{split}_0-ilvad-512.json"),
        (f"{split}: ★ ILVAD-Anchor* (U3*)", f"{OUT_DIR}/{split}_0-u3_star_anchor_n500-512.json"),
    ]
    for name, fp in cands:
        if not os.path.exists(fp):
            continue
        r = ev.evaluate_pope_file(fp, None if "Greedy" in name else bpath, max_samples=500)
        if r["n"] == 0:
            continue
        da = f"{r['delta_acc']:+6.2f}" if "delta_acc" in r else "   —  "
        fb = f"{r['fix']}/{r['break']}" if "fix" in r else "—"
        ps = f"{r['mcnemar_p']:.2e}" if "mcnemar_p" in r else "—"
        print(
            f"{name:40s} {r['n']:4d} {r['acc']:6.2f} {r['precision']:6.2f} {r['recall']:6.2f} "
            f"{r['f1']:6.2f} {r['yes_rate']:6.2f} {r['avg_words']:6.1f} {da:>7s} {fb:>8s} {ps:>9s}"
        )

print("\n" + "=" * 124)
print("LLAVA-BENCH-IN-THE-WILD (n=60) — TEXT QUALITY")
print("=" * 124)
wild_cands = [
    ("Greedy (base)", f"{BASE_DIR}/llava_wild_0-greedy-512.json"),
    ("Official ILVAD", f"{BASE_DIR}/llava_wild_0-ilvad-512.json"),
    ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/llava_wild_0-ascd-512.json"),
    ("U1 Adaptive-Anchor (H>=0.4)", f"{OUT_DIR}/llava_wild_0-u1_anchor_h04-512.json"),
    ("★ ILVAD-Anchor* (U3*, λ=0.5,RG4)", f"{OUT_DIR}/llava_wild_0-u3_star_anchor-512.json"),
]
print(f"{'Method':33s} {'N':>4s} {'Words':>6s} {'Min/Max':>9s} {'Rep5%':>6s} {'Trnc%':>6s} {'<20w%':>6s} {'Avgλ':>6s} {'RGHit':>6s}")
for name, fp in wild_cands:
    if not os.path.exists(fp):
        continue
    rows = ev.load_jsonl(fp)
    if not rows:
        continue
    q = ev.compute_text_quality(rows)
    meta_fp = fp.replace(".json", "_meta.json")
    lam_s = rg_s = "—"
    if os.path.exists(meta_fp):
        m = json.load(open(meta_fp))
        lam_s = f"{m['avg_kv_mix']:.2f}" if "avg_kv_mix" in m else "—"
        rg_s = f"{m['repeat_guard_hits']}" if "repeat_guard_hits" in m else "—"
    print(
        f"{name:33s} {q['n']:4d} {q['avg_words']:6.1f} {q['min_words']:>4d}/{q['max_words']:<4d} "
        f"{q['rep5_pct']:6.1f} {q['trunc_pct']:6.1f} {q['short20_pct']:6.1f} {lam_s:>6s} {rg_s:>6s}"
    )
