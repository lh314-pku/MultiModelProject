"""
Unified Evaluation Suite for ILVAD Reproduction & Improvement (Phase 0 / Route 2).

Features:
  1. POPE: Official parser (first sentence, strip commas, No/no/not -> 0 else 1),
     Acc / Prec / Rec / F1 / YesRate / AvgWords + Paired Fix/Break & exact McNemar p-value.
  2. Text Quality (CHAIR / LLaVA-Wild / POPE): Avg/Min/Max words, <20w rate, >200w rate,
     5-gram repetition rate, truncation rate.
  3. Official CHAIR + Length-Matched CHAIR:
     - Uses the exact official CHAIR logic (synonyms.txt + inflect singularization +
       nltk word_tokenize + double-word rules + MSCOCO segment & caption GT union).
     - Computes CHAIR_S, CHAIR_I, Recall, AvgWords, Rep5, Trunc.
     - Computes Paired Per-Image and Global Length-Matched baseline CHAIR so length
       confounding is strictly separated from true hallucination reduction.
  4. Zero third-party dependencies for POPE & Text Quality (pure Python stdlib);
     Official CHAIR requires `nltk` (punkt/punkt_tab) and `inflect`.
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Statistical helpers (pure Python stdlib, exact two-sided McNemar test)
# ---------------------------------------------------------------------------

def exact_mcnemar_p(fix: int, brk: int) -> float:
    """Exact two-sided binomial p-value for paired McNemar test (n = fix + brk)."""
    n = fix + brk
    if n == 0:
        return 1.0
    k = min(fix, brk)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled and capped at 1.0
    # Use log-space for large n to avoid float overflow
    if n <= 1000:
        prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    else:
        log2 = math.log(2.0)
        lgamma_n1 = math.lgamma(n + 1)
        terms = [
            math.exp(lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2)
            for i in range(k + 1)
        ]
        prob = sum(terms)
    return min(1.0, 2.0 * prob)


def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Text quality metrics (matching project protocol)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z']+")


def has_repeated_ngram(text: str, n: int = 5) -> bool:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < n + 1:
        return False
    seen = set()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def is_truncated(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    return s[-1] not in ".!?\"'"


def compute_text_quality(rows: List[dict]) -> dict:
    texts = [r.get("text", "") for r in rows]
    n = max(len(texts), 1)
    lens = [len(t.split()) for t in texts]
    rep5 = sum(1 for t in texts if has_repeated_ngram(t, 5)) / n
    trunc = sum(1 for t in texts if is_truncated(t)) / n
    short20 = sum(1 for l in lens if l < 20) / n
    long200 = sum(1 for l in lens if l > 200) / n
    return {
        "n": len(texts),
        "avg_words": sum(lens) / n,
        "min_words": min(lens) if lens else 0,
        "max_words": max(lens) if lens else 0,
        "rep5_pct": rep5 * 100.0,
        "trunc_pct": trunc * 100.0,
        "short20_pct": short20 * 100.0,
        "long200_pct": long200 * 100.0,
    }


# ---------------------------------------------------------------------------
# POPE evaluation (exact official parser from shared/eval/eval.py)
# ---------------------------------------------------------------------------

def parse_pope_pred(text: str) -> int:
    """Official ILVAD/POPE rule: first sentence -> strip commas -> check No/no/not."""
    if "." in text:
        text = text.split(".")[0]
    text = text.replace(",", "")
    words = text.split(" ")
    if "No" in words or "not" in words or "no" in words or "Not" in words:
        return 0
    return 1


def parse_pope_gt(gt) -> int:
    if gt is not None and "no" in str(gt).lower():
        return 0
    return 1


def evaluate_pope_file(
    path: str,
    baseline_path: Optional[str] = None,
    max_samples: int = 0,
) -> dict:
    rows = load_jsonl(path)
    if max_samples > 0:
        rows = rows[:max_samples]

    preds = {}
    gts = {}
    for r in rows:
        qid = r["question_id"]
        preds[qid] = parse_pope_pred(r["text"])
        gts[qid] = parse_pope_gt(r["gt"])

    qids = list(preds.keys())
    tp = tn = fp = fn = 0
    for qid in qids:
        p, y = preds[qid], gts[qid]
        if p == 1 and y == 1:
            tp += 1
        elif p == 1 and y == 0:
            fp += 1
        elif p == 0 and y == 0:
            tn += 1
        else:
            fn += 1

    n = len(qids)
    acc = (tp + tn) / max(n, 1) * 100.0
    prec = tp / max(tp + fp, 1e-9) * 100.0
    rec = tp / max(tp + fn, 1e-9) * 100.0
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    yes_rate = (tp + fp) / max(n, 1) * 100.0
    tq = compute_text_quality(rows)

    res = {
        "file": os.path.basename(path),
        "n": n,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "yes_rate": yes_rate,
        "avg_words": tq["avg_words"],
        "rep5_pct": tq["rep5_pct"],
    }

    if baseline_path is not None:
        base_rows = load_jsonl(baseline_path)
        base_map = {r["question_id"]: (parse_pope_pred(r["text"]), parse_pope_gt(r["gt"])) for r in base_rows}
        common = [q for q in qids if q in base_map]
        fix = brk = base_correct = cand_correct = 0
        y2n = n2y = 0
        for q in common:
            bp, by = base_map[q]
            cp, cy = preds[q], gts[q]
            b_ok = bp == by
            c_ok = cp == cy
            base_correct += int(b_ok)
            cand_correct += int(c_ok)
            if (not b_ok) and c_ok:
                fix += 1
            elif b_ok and (not c_ok):
                brk += 1
            if bp == 1 and cp == 0:
                y2n += 1
            elif bp == 0 and cp == 1:
                n2y += 1
        res["paired_n"] = len(common)
        res["delta_acc"] = (cand_correct - base_correct) / max(len(common), 1) * 100.0
        res["fix"] = fix
        res["break"] = brk
        res["mcnemar_p"] = exact_mcnemar_p(fix, brk)
        res["yes_to_no"] = y2n
        res["no_to_yes"] = n2y

    return res


# ---------------------------------------------------------------------------
# Official CHAIR Evaluator (exact match to shared/eval/chair.py, no Java needed)
# ---------------------------------------------------------------------------

class OfficialChairEvaluator:
    """
    Exact re-implementation of `shared/eval/chair.py` CHAIR_S / CHAIR_I / Recall
    without requiring Java/pycocoevalcap, plus fast GT caching and length-matched evaluation.
    """

    COCO_DOUBLE_WORDS = [
        "motor bike", "motor cycle", "air plane", "traffic light", "street light",
        "traffic signal", "stop light", "fire hydrant", "stop sign", "parking meter",
        "suit case", "sports ball", "baseball bat", "baseball glove", "tennis racket",
        "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear",
        "hair drier", "potted plant", "bow tie", "laptop computer", "stove top oven",
        "home plate", "train track",
    ]
    ANIMAL_WORDS = [
        "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "animal", "cub",
    ]
    VEHICLE_WORDS = ["jet", "train"]

    def __init__(self, synonyms_path: str, coco_ann_dir: str, allow_val_only: bool = False):
        import inflect
        import nltk

        self.nltk = nltk
        self.inflect_engine = inflect.engine()
        self.coco_ann_dir = coco_ann_dir
        self.allow_val_only = allow_val_only

        # Ensure tokenizer exists; fall back to built-in pure-Python TreebankWordTokenizer if punkt is absent
        try:
            nltk.word_tokenize("a dog on a bench.")
            self._word_tokenize = nltk.word_tokenize
            self.tok_backend = "nltk.punkt"
        except LookupError:
            from nltk.tokenize import TreebankWordTokenizer

            _tb = TreebankWordTokenizer()

            def _fallback_wt(s: str) -> List[str]:
                out = []
                for sent in re.split(r"(?<=[.!?])\s+", s.strip()):
                    if sent:
                        out.extend(_tb.tokenize(sent))
                return out

            self._word_tokenize = _fallback_wt
            self.tok_backend = "nltk.TreebankWordTokenizer"

        with open(synonyms_path, "r", encoding="utf-8") as f:
            synonyms = [s.strip().split(", ") for s in f.readlines() if s.strip()]
        self.mscoco_objects = set()
        self.inverse_synonym_dict = {}
        for syn_list in synonyms:
            for s in syn_list:
                self.mscoco_objects.add(s)
                self.inverse_synonym_dict[s] = syn_list[0]

        self.double_word_dict = {dw: dw for dw in self.COCO_DOUBLE_WORDS}
        for aw in self.ANIMAL_WORDS:
            self.double_word_dict[f"baby {aw}"] = aw
            self.double_word_dict[f"adult {aw}"] = aw
        for vw in self.VEHICLE_WORDS:
            self.double_word_dict[f"passenger {vw}"] = vw
        self.double_word_dict["bow tie"] = "tie"
        self.double_word_dict["toilet seat"] = "toilet"
        self.double_word_dict["wine glas"] = "wine glass"

        self.imid_to_objects: Dict[int, set] = {}
        self.mode = "uninitialized"

    def caption_to_words(self, caption: str) -> Tuple[List[str], List[str]]:
        words = self._word_tokenize(caption.lower())
        p = self.inflect_engine
        words = [p.singular_noun(w) if p.singular_noun(w) else w for w in words]

        i = 0
        double_words = []
        while i < len(words):
            dw = " ".join(words[i : i + 2])
            if dw in self.double_word_dict:
                double_words.append(self.double_word_dict[dw])
                i += 2
            else:
                double_words.append(words[i])
                i += 1
        words = double_words

        if "toilet" in words and "seat" in words:
            words = [w for w in words if w != "seat"]

        kept = [w for w in words if w in self.mscoco_objects]
        node_words = [self.inverse_synonym_dict[w] for w in kept]
        return kept, node_words

    def load_gt_for_imids(self, imids: set):
        missing = set(imids) - set(self.imid_to_objects.keys())
        if not missing:
            return
        for imid in missing:
            self.imid_to_objects[imid] = set()

        val_inst = os.path.join(self.coco_ann_dir, "instances_val2014.json")
        trn_inst = os.path.join(self.coco_ann_dir, "instances_train2014.json")
        val_caps = os.path.join(self.coco_ann_dir, "captions_val2014.json")
        trn_caps = os.path.join(self.coco_ann_dir, "captions_train2014.json")

        inst_files = [val_inst]
        cap_files = [val_caps]
        if os.path.exists(trn_inst) and os.path.exists(trn_caps):
            inst_files.append(trn_inst)
            cap_files.append(trn_caps)
            self.mode = "OFFICIAL (train+val seg+cap)"
        elif self.allow_val_only and os.path.exists(val_inst) and os.path.exists(val_caps):
            self.mode = "VAL-ONLY (val2014 seg+cap)"
        else:
            raise FileNotFoundError(
                f"Missing COCO annotations in {self.coco_ann_dir}. "
                "Need instances_val2014.json & captions_val2014.json (and train2014 for full official, or pass --allow_val_only)."
            )

        for fp in inst_files:
            data = json.load(open(fp, "r", encoding="utf-8"))
            id_to_name = {c["id"]: c["name"] for c in data["categories"]}
            for ann in data["annotations"]:
                imid = ann["image_id"]
                if imid in missing:
                    self.imid_to_objects[imid].add(self.inverse_synonym_dict[id_to_name[ann["category_id"]]])

        for fp in cap_files:
            data = json.load(open(fp, "r", encoding="utf-8"))
            for ann in data["annotations"]:
                imid = ann["image_id"]
                if imid in missing:
                    _, node_words = self.caption_to_words(ann["caption"])
                    self.imid_to_objects[imid].update(node_words)

    def evaluate_rows(self, rows: List[dict]) -> dict:
        imids = {int(r["question_id"]) for r in rows}
        self.load_gt_for_imids(imids)

        num_caps = 0
        num_hal_caps = 0
        hal_words = 0
        coco_words = 0
        gt_total = 0
        gt_recalled = 0
        per_image_hal = {}

        for r in rows:
            imid = int(r["question_id"])
            cap = " ".join(r.get("text", "").split())
            _, node_words = self.caption_to_words(cap)
            gt_objs = self.imid_to_objects[imid]

            coco_words += len(node_words)
            hal = False
            for nw in node_words:
                if nw not in gt_objs:
                    hal_words += 1
                    hal = True
            num_caps += 1
            if hal:
                num_hal_caps += 1
            per_image_hal[imid] = int(hal)

            gt_total += len(gt_objs)
            gt_recalled += len(set(node_words) & gt_objs)

        tq = compute_text_quality(rows)
        return {
            "mode": self.mode,
            "n": num_caps,
            "chair_s": num_hal_caps / max(num_caps, 1) * 100.0,
            "chair_i": hal_words / max(coco_words, 1) * 100.0,
            "recall": gt_recalled / max(gt_total, 1) * 100.0,
            "avg_words": tq["avg_words"],
            "rep5_pct": tq["rep5_pct"],
            "trunc_pct": tq["trunc_pct"],
            "short20_pct": tq["short20_pct"],
            "per_image_hal": per_image_hal,
        }


def truncate_to_words(text: str, max_words: int) -> str:
    ws = text.split()
    return " ".join(ws[: max(max_words, 0)])


def evaluate_chair_with_length_match(
    evaluator: OfficialChairEvaluator,
    cand_rows: List[dict],
    base_rows: Optional[List[dict]] = None,
) -> dict:
    res = evaluator.evaluate_rows(cand_rows)
    if base_rows is None:
        return res

    base_by_id = {int(r["question_id"]): r for r in base_rows}
    cand_by_id = {int(r["question_id"]): r for r in cand_rows}
    common_ids = [int(r["question_id"]) for r in cand_rows if int(r["question_id"]) in base_by_id]

    # 1) Global mean-word truncation of baseline (matching HANDOVER.md protocol)
    target_mean_w = max(1, int(round(res["avg_words"])))
    base_global_trunc = [
        {"question_id": iid, "text": truncate_to_words(base_by_id[iid]["text"], target_mean_w)}
        for iid in common_ids
    ]
    base_global_res = evaluator.evaluate_rows(base_global_trunc)

    # 2) Strict per-image length-matched truncation of baseline
    base_perimg_trunc = [
        {
            "question_id": iid,
            "text": truncate_to_words(
                base_by_id[iid]["text"],
                len(cand_by_id[iid]["text"].split()),
            ),
        }
        for iid in common_ids
    ]
    base_perimg_res = evaluator.evaluate_rows(base_perimg_trunc)

    # 3) Paired McNemar on CHAIR_S (sentence-level hallucination fixed vs broken)
    cand_hal = res["per_image_hal"]
    base_raw_res = evaluator.evaluate_rows([base_by_id[iid] for iid in common_ids])
    base_hal = base_raw_res["per_image_hal"]
    fix = sum(1 for iid in common_ids if base_hal[iid] == 1 and cand_hal[iid] == 0)
    brk = sum(1 for iid in common_ids if base_hal[iid] == 0 and cand_hal[iid] == 1)

    # Paired McNemar vs per-image length-matched baseline
    lm_hal = base_perimg_res["per_image_hal"]
    lm_fix = sum(1 for iid in common_ids if lm_hal[iid] == 1 and cand_hal[iid] == 0)
    lm_brk = sum(1 for iid in common_ids if lm_hal[iid] == 0 and cand_hal[iid] == 1)

    res["paired_vs_base"] = {
        "n": len(common_ids),
        "raw_base_chair_s": base_raw_res["chair_s"],
        "raw_delta_chair_s": res["chair_s"] - base_raw_res["chair_s"],
        "raw_fix": fix,
        "raw_break": brk,
        "raw_mcnemar_p": exact_mcnemar_p(fix, brk),
        "global_lm_words": target_mean_w,
        "global_lm_base_chair_s": base_global_res["chair_s"],
        "global_lm_true_delta": res["chair_s"] - base_global_res["chair_s"],
        "perimg_lm_base_chair_s": base_perimg_res["chair_s"],
        "perimg_lm_true_delta": res["chair_s"] - base_perimg_res["chair_s"],
        "perimg_lm_fix": lm_fix,
        "perimg_lm_break": lm_brk,
        "perimg_lm_mcnemar_p": exact_mcnemar_p(lm_fix, lm_brk),
    }
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def default_synonyms_path() -> str:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "vendor" / "eval" / "synonyms.txt",
        here.parent / "official" / "eval" / "synonyms.txt",
        here.parent / "shared" / "eval" / "synonyms.txt",
        here / "synonyms.txt",
        Path("eval/synonyms.txt"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return "eval/synonyms.txt"


def audit_directory(out_dir: str, coco_ann_dir: Optional[str], synonyms_path: str, allow_val_only: bool):
    """Run full Phase-0 audit over a directory containing greedy & candidate JSONL outputs."""
    files = sorted(glob.glob(os.path.join(out_dir, "*.json")))
    if not files:
        print(f"[WARN] No .json files found in {out_dir}")
        return

    pope_files = [f for f in files if os.path.basename(f).startswith("pope_")]
    chair_files = [f for f in files if os.path.basename(f).startswith("chair_")]
    wild_files = [f for f in files if os.path.basename(f).startswith("llava_wild_")]

    if pope_files:
        print("\n================ POPE (Official Parser + Paired McNemar) ================")
        print(f"{'File':42s} {'N':>5s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'Yes%':>6s} {'Words':>6s} {'ΔAcc':>7s} {'Fix/Brk':>9s} {'p':>9s}")
        for f in pope_files:
            bn = os.path.basename(f)
            base_f = None
            if "-greedy-" not in bn:
                # Match corresponding greedy split file
                split_prefix = bn.split("-")[0]
                cands = [x for x in pope_files if os.path.basename(x).startswith(split_prefix + "-greedy-")]
                if cands:
                    base_f = cands[0]
            r = evaluate_pope_file(f, base_f)
            delta_s = f"{r['delta_acc']:+6.2f}" if "delta_acc" in r else "   —  "
            fb_s = f"{r['fix']}/{r['break']}" if "fix" in r else "—"
            p_s = f"{r['mcnemar_p']:.2e}" if "mcnemar_p" in r else "—"
            print(
                f"{bn:42s} {r['n']:5d} {r['acc']:6.2f} {r['precision']:6.2f} {r['recall']:6.2f} "
                f"{r['f1']:6.2f} {r['yes_rate']:6.2f} {r['avg_words']:6.1f} {delta_s:>7s} {fb_s:>9s} {p_s:>9s}"
            )

    if chair_files:
        print("\n================ CHAIR (Text Quality + Official/Length-Matched CHAIR) ================")
        evaluator = None
        if coco_ann_dir:
            evaluator = OfficialChairEvaluator(synonyms_path, coco_ann_dir, allow_val_only=allow_val_only)
            print(f"[CHAIR Evaluator Mode: {evaluator.mode}]")
            print(f"{'File':36s} {'N':>4s} {'Words':>6s} {'Rep5%':>6s} {'Trnc%':>6s} {'CH_S↓':>6s} {'CH_I↓':>6s} {'Rec↑':>6s} {'LM_ΔS':>7s} {'LM_p':>9s}")
        else:
            print("[No --coco_ann_dir provided -> reporting Text Quality only; pass --coco_ann_dir on Colab/3090 for Official CHAIR]")
            print(f"{'File':36s} {'N':>4s} {'Words':>6s} {'Min/Max':>9s} {'<20w%':>6s} {'Rep5%':>6s} {'Trnc%':>6s}")

        for f in chair_files:
            bn = os.path.basename(f)
            rows = load_jsonl(f)
            if evaluator is not None:
                base_rows = None
                if "-greedy-" not in bn:
                    seed_prefix = bn.split("-")[0]
                    cands = [x for x in chair_files if os.path.basename(x).startswith(seed_prefix + "-greedy-")]
                    if cands:
                        base_rows = load_jsonl(cands[0])
                r = evaluate_chair_with_length_match(evaluator, rows, base_rows)
                pb = r.get("paired_vs_base")
                lm_d = f"{pb['perimg_lm_true_delta']:+6.2f}" if pb else "   —  "
                lm_p = f"{pb['perimg_lm_mcnemar_p']:.2e}" if pb else "—"
                print(
                    f"{bn:36s} {r['n']:4d} {r['avg_words']:6.1f} {r['rep5_pct']:6.1f} {r['trunc_pct']:6.1f} "
                    f"{r['chair_s']:6.2f} {r['chair_i']:6.2f} {r['recall']:6.2f} {lm_d:>7s} {lm_p:>9s}"
                )
            else:
                tq = compute_text_quality(rows)
                mm = f"{tq['min_words']}/{tq['max_words']}"
                print(
                    f"{bn:36s} {tq['n']:4d} {tq['avg_words']:6.1f} {mm:>9s} "
                    f"{tq['short20_pct']:6.1f} {tq['rep5_pct']:6.1f} {tq['trunc_pct']:6.1f}"
                )

    if wild_files:
        print("\n================ LLaVA-Bench-in-the-Wild (Text Quality) ================")
        print(f"{'File':36s} {'N':>4s} {'Words':>6s} {'Min/Max':>9s} {'Rep5%':>6s} {'Trnc%':>6s}")
        for f in wild_files:
            bn = os.path.basename(f)
            tq = compute_text_quality(load_jsonl(f))
            mm = f"{tq['min_words']}/{tq['max_words']}"
            print(
                f"{bn:36s} {tq['n']:4d} {tq['avg_words']:6.1f} {mm:>9s} "
                f"{tq['rep5_pct']:6.1f} {tq['trunc_pct']:6.1f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Unified ILVAD / ILVAD++ / ASCD Evaluation Suite")
    parser.add_argument("--audit_dir", type=str, default=None, help="Audit all JSONL files in a directory")
    parser.add_argument("--task", choices=["pope", "chair", "wild"], default=None, help="Single/paired task mode")
    parser.add_argument("--cand", type=str, default=None, help="Candidate JSONL file")
    parser.add_argument("--base", type=str, default=None, help="Paired baseline (e.g. greedy) JSONL file")
    parser.add_argument("--max_samples", type=int, default=0, help="Optional prefix truncation for subset eval")
    parser.add_argument("--coco_ann_dir", type=str, default=None, help="Path to COCO annotations directory")
    parser.add_argument("--synonyms_path", type=str, default=default_synonyms_path())
    parser.add_argument("--allow_val_only", action="store_true", help="Allow val2014-only GT when train2014 is absent")
    parser.add_argument("--json_out", type=str, default=None, help="Optional path to dump JSON report")
    args = parser.parse_args()

    if args.audit_dir:
        audit_directory(args.audit_dir, args.coco_ann_dir, args.synonyms_path, args.allow_val_only)
        return

    if not args.task or not args.cand:
        parser.error("Provide either --audit_dir DIR or (--task TASK --cand FILE).")

    if args.task == "pope":
        res = evaluate_pope_file(args.cand, args.base, max_samples=args.max_samples)
    elif args.task == "wild":
        rows = load_jsonl(args.cand)
        if args.max_samples > 0:
            rows = rows[: args.max_samples]
        res = compute_text_quality(rows)
    else:
        cand_rows = load_jsonl(args.cand)
        if args.max_samples > 0:
            cand_rows = cand_rows[: args.max_samples]
        base_rows = load_jsonl(args.base) if args.base else None
        if args.coco_ann_dir:
            ev = OfficialChairEvaluator(args.synonyms_path, args.coco_ann_dir, allow_val_only=args.allow_val_only)
            res = evaluate_chair_with_length_match(ev, cand_rows, base_rows)
            res.pop("per_image_hal", None)
        else:
            res = compute_text_quality(cand_rows)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
