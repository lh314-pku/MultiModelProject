#!/usr/bin/env python3
"""Comprehensive unified evaluator for ALL Phase 0-3 experiments (CHAIR n=100 & n=500, POPE 3 splits, LLaVA-Wild, Latency)."""
import json
import os
import sys

sys.path.insert(0, "/home/liruixiang/ilvad/ilvad_plus")
import eval_unified as ev

BASE_DIR = "/data/liruixiang/ilvad_repro/baselines_gpu/llava-1.5-7b-hf"
OUT_DIR = "/data/liruixiang/ilvad_repro/outputs_ilvad_plus/llava-1.5-7b-hf"
LAT_JSON = "/data/liruixiang/ilvad_repro/outputs_ilvad_plus/latency_benchmark_gpu8_n20.json"

ce = ev.OfficialChairEvaluator(
    "/home/liruixiang/ilvad/official/eval/synonyms.txt",
    "/home/liruixiang/ilvad/official/data/coco/annotations",
)
base500 = ev.load_jsonl(f"{BASE_DIR}/chair_0-greedy-512.json")
base100 = base500[:100]

def print_chair_table(title, cands, n_cap, base_rows):
    print("=" * 116)
    print(title)
    print("=" * 116)
    print(
        f"{'Method':32s} {'N':>4s} {'Words':>6s} {'Rep5%':>6s} {'Trnc%':>6s} "
        f"{'CH_S↓':>6s} {'CH_I↓':>6s} {'Rec%↑':>6s} {'LM_ΔS':>7s} {'LM_p':>9s} {'Gate%':>6s} {'Flip%':>6s} {'Tok/s':>6s}"
    )
    for name, fp in cands:
        if not os.path.exists(fp):
            continue
        rows = ev.load_jsonl(fp)[:n_cap]
        if not rows:
            continue
        b_use = None if "Greedy" in name else base_rows[:len(rows)]
        r = ev.evaluate_chair_with_length_match(ce, rows, b_use)
        pb = r.get("paired_vs_base")
        lmd = f"{pb['perimg_lm_true_delta']:+6.2f}" if pb else "   —  "
        lmp = f"{pb['perimg_lm_mcnemar_p']:.2e}" if pb else "—"
        meta_fp = fp.replace(".json", "_meta.json")
        g_s = f_s = t_s = "—"
        if os.path.exists(meta_fp):
            m = json.load(open(meta_fp))
            g_s = f"{m['gate_on_rate_pct']:.1f}" if "gate_on_rate_pct" in m else "—"
            f_s = f"{m['token_flip_rate_pct']:.1f}" if "token_flip_rate_pct" in m else "—"
            t_s = f"{m.get('tokens_per_sec', 0):.1f}"
        print(
            f"{name:32s} {r['n']:4d} {r['avg_words']:6.1f} {r['rep5_pct']:6.1f} {r['trunc_pct']:6.1f} "
            f"{r['chair_s']:6.2f} {r['chair_i']:6.2f} {r['recall']:6.2f} {lmd:>7s} {lmp:>9s} {g_s:>6s} {f_s:>6s} {t_s:>6s}"
        )

chair100_cands = [
    ("Greedy (base)", f"{BASE_DIR}/chair_0-greedy-512.json"),
    ("Official ILVAD (100%, DirtyKV)", f"{BASE_DIR}/chair_0-ilvad-512.json"),
    ("v2 Vocab+CleanKV (kv=0.0)", f"{OUT_DIR}/chair_0-v2_chair_m2_cleankv_n100-512.json"),
    ("v4 Vocab+KVMix0.5 (kv=0.5)", f"{OUT_DIR}/chair_0-v4_chair_vocab_kvmix05_n100-512.json"),
    ("v4 Vocab+DirtyKV (kv=1.0)", f"{OUT_DIR}/chair_0-v4_chair_vocab_dirtykv_n100-512.json"),
    ("v3 All+CleanKV (kv=0.0)", f"{OUT_DIR}/chair_0-v3_chair_all_cleankv_n100-512.json"),
    ("v4 All+KVMix0.25 (kv=0.25)", f"{OUT_DIR}/chair_0-v4_chair_all_kvmix025_n100-512.json"),
    ("v4 Ent04+KVMix0.5 (H>=0.4)", f"{OUT_DIR}/chair_0-v4_chair_ent04_kvmix05_n100-512.json"),
    ("v4 All+KVMix0.5 (kv=0.5)", f"{OUT_DIR}/chair_0-v4_chair_all_kvmix05_n100-512.json"),
    ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/chair_0-ascd_n100-512.json"),
    ("ASCD Neg-Only (pos_a=0)", f"{OUT_DIR}/chair_0-ascd_negonly_n100-512.json"),
]
print_chair_table("CHAIR SEED 0 (n=100) — FULL ABLATION & PARETO SPECTRUM", chair100_cands, 100, base100)

chair500_cands = [
    ("Greedy (base)", f"{BASE_DIR}/chair_0-greedy-512.json"),
    ("Official ILVAD (100%, DirtyKV)", f"{BASE_DIR}/chair_0-ilvad-512.json"),
    ("ILVAD++ All+KVMix0.5 (DampedKV)", f"{OUT_DIR}/chair_0-p3_chair_all_kvmix05-512.json"),
    ("ILVAD++ Vocab+DirtyKV (Low-Rep)", f"{OUT_DIR}/chair_0-p3_chair_vocab_dirtykv-512.json"),
    ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/chair_0-p3_ascd-512.json"),
]
print()
print_chair_table("FULL CHAIR SEED 0 (n=500) — MAIN HEAD-TO-HEAD BENCHMARK", chair500_cands, 500, base500)

print("\n" + "=" * 116)
print("POPE 3 SPLITS (n=500) — OFFICIAL PARSER + PAIRED MCNEMAR")
print("=" * 116)
print(
    f"{'Split / Method':36s} {'N':>4s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} "
    f"{'Yes%':>6s} {'Words':>6s} {'ΔAcc':>7s} {'Fix/Brk':>8s} {'p':>9s}"
)
for split, extra in [
    ("pope_adversarial", [
        ("ILVAD++ Vocab+CleanKV a=5", f"{OUT_DIR}/pope_adversarial_0-v2_pope_m2_cleankv_a5_n500-512.json"),
        ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/pope_adversarial_0-ascd_n500-512.json"),
    ]),
    ("pope_popular", [
        ("ILVAD++ Vocab+CleanKV a=5", f"{OUT_DIR}/pope_popular_0-p3_vocab_cleankv_a5_n500-512.json"),
        ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/pope_popular_0-p3_ascd_n500-512.json"),
    ]),
    ("pope_random", [
        ("ILVAD++ Vocab+CleanKV a=5", f"{OUT_DIR}/pope_random_0-p3_vocab_cleankv_a5_n500-512.json"),
        ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/pope_random_0-p3_ascd_n500-512.json"),
    ]),
]:
    bpath = f"{BASE_DIR}/{split}_0-greedy-512.json"
    cands = [
        (f"{split}: Greedy", bpath),
        (f"{split}: Official ILVAD", f"{BASE_DIR}/{split}_0-ilvad-512.json"),
    ] + [(f"{split}: {lbl}", fp) for lbl, fp in extra]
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
            f"{name:36s} {r['n']:4d} {r['acc']:6.2f} {r['precision']:6.2f} {r['recall']:6.2f} "
            f"{r['f1']:6.2f} {r['yes_rate']:6.2f} {r['avg_words']:6.1f} {da:>7s} {fb:>8s} {ps:>9s}"
        )

print("\n" + "=" * 116)
print("LLAVA-BENCH-IN-THE-WILD (n=60) — TEXT QUALITY")
print("=" * 116)
wild_cands = [
    ("Greedy (base)", f"{BASE_DIR}/llava_wild_0-greedy-512.json"),
    ("Official ILVAD (a=4, b=0.2)", f"{BASE_DIR}/llava_wild_0-ilvad-512.json"),
    ("ILVAD++ Vocab+CleanKV", f"{OUT_DIR}/llava_wild_0-p3_wild_vocab_cleankv-512.json"),
    ("ILVAD++ All+KVMix0.5", f"{OUT_DIR}/llava_wild_0-p3_wild_all_kvmix05-512.json"),
    ("ASCD (AAAI 2026, exact)", f"{OUT_DIR}/llava_wild_0-ascd-512.json"),
]
print(f"{'Method':32s} {'N':>4s} {'Words':>6s} {'Min/Max':>9s} {'Rep5%':>6s} {'Trnc%':>6s} {'<20w%':>6s}")
for name, fp in wild_cands:
    if not os.path.exists(fp):
        continue
    rows = ev.load_jsonl(fp)
    if not rows:
        continue
    q = ev.compute_text_quality(rows)
    print(
        f"{name:32s} {q['n']:4d} {q['avg_words']:6.1f} {q['min_words']:>4d}/{q['max_words']:<4d} "
        f"{q['rep5_pct']:6.1f} {q['trunc_pct']:6.1f} {q['short20_pct']:6.1f}"
    )

if os.path.exists(LAT_JSON):
    print("\n" + "=" * 116)
    print("SAME-GPU IDLE RTX 3090 LATENCY & PEAK VRAM BENCHMARK (CHAIR Seed 0, n=20)")
    print("=" * 116)
    lat = json.load(open(LAT_JSON))
    base_s = lat[0]["sec_per_img"] if lat else 1.0
    print(f"{'Method':28s} {'AvgTok':>7s} {'Sec/Img':>8s} {'Overhead':>9s} {'Tok/s':>7s} {'PeakVRAM(GB)':>13s}")
    for row in lat:
        oh = f"{row['sec_per_img']/base_s:.2f}x"
        print(
            f"{row['method']:28s} {row['avg_tokens']:7.1f} {row['sec_per_img']:8.2f} "
            f"{oh:>9s} {row['tokens_per_sec']:7.2f} {row['peak_vram_gb']:13.3f}"
        )
