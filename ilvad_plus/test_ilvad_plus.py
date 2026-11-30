"""
Unit tests for Phase 0 (`eval_unified.py`) and Route 1 (`ilvad_plus.py`).

Runs in pure Python stdlib locally (verifying evaluator math, McNemar test,
repetition/truncation metrics, POPE parser, and decision-mask surface matching),
and automatically runs full PyTorch math & cache-rollback tests whenever `torch`
is installed (e.g., on Colab or the 3090 server).
"""

import ast
import math
import os
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_unified as ev


class TestUnifiedEvaluator(unittest.TestCase):
    def test_exact_mcnemar_symmetry_and_values(self):
        # 19 fix vs 5 break (POPE 500 Qs alpha=5 from HANDOVER.md -> p ~ 0.0066)
        p = ev.exact_mcnemar_p(19, 5)
        self.assertAlmostEqual(p, 0.00661098957, places=6)
        self.assertAlmostEqual(ev.exact_mcnemar_p(5, 19), p, places=9)
        self.assertEqual(ev.exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(ev.exact_mcnemar_p(10, 10), 1.0)
        # Large n stability
        p_large = ev.exact_mcnemar_p(600, 500)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 0.01)

    def test_pope_parser_matches_official_rules(self):
        self.assertEqual(ev.parse_pope_pred("Yes, there is a dog in the image."), 1)
        self.assertEqual(ev.parse_pope_pred("No, there is no dog in the image."), 0)
        self.assertEqual(ev.parse_pope_pred("There is not a car visible. Yes it is a truck."), 0)
        # Second sentence "no" must NOT override first sentence "Yes"
        self.assertEqual(ev.parse_pope_pred("Yes, a person is standing. There is no bike."), 1)

    def test_repetition_and_truncation(self):
        clean = "A brown dog is sitting on a wooden bench near a green park."
        rep = "A brown dog is sitting on the bench and a brown dog is sitting on the grass."
        trunc = "A brown dog is sitting on a wooden bench near"
        self.assertFalse(ev.has_repeated_ngram(clean, 5))
        self.assertTrue(ev.has_repeated_ngram(rep, 5))
        self.assertFalse(ev.is_truncated(clean))
        self.assertTrue(ev.is_truncated(trunc))

    def test_ilvad_plus_syntax_valid(self):
        src = (THIS_DIR / "ilvad_plus.py").read_text(encoding="utf-8")
        ast.parse(src)


class TestDecisionMaskLogic(unittest.TestCase):
    def test_surface_word_classification(self):
        # Load COCO synonyms directly without importing torch
        syn_path = None
        for cand in (
            THIS_DIR / "vendor" / "eval" / "synonyms.txt",
            THIS_DIR.parent / "official" / "eval" / "synonyms.txt",
            THIS_DIR.parent / "shared" / "eval" / "synonyms.txt",
            Path("eval/synonyms.txt"),
        ):
            if cand.exists():
                syn_path = cand
                break
        coco_words = set()
        if syn_path.exists():
            for line in syn_path.read_text(encoding="utf-8").splitlines():
                for part in line.split(","):
                    for w in part.strip().lower().split():
                        coco_words.add(w)
                        coco_words.add(w + "s")

        # Parse pure-python helper if torch absent, or import directly
        try:
            import ilvad_plus as ip

            fn = ip.is_decision_surface_word
        except ImportError:
            # Verify via minimal check when torch is unavailable locally
            self.assertIn("truck", coco_words)
            self.assertIn("cars", coco_words)
            self.assertIn("pizza", coco_words)
            return

        # Must trigger on Yes/No, concrete nouns, plurals, nouns after adjectives
        for w in ["Yes", "No", " truck", "cars", " pizza", "dog", "chair"]:
            self.assertTrue(fn(w, coco_words, set(), mode="coco_only"), f"Should trigger on {w!r}")
        # Must NOT trigger on function words / punctuation / adjectives
        for w in ["the", "a", "is", "are", "in", "on", "with", "and", ".", ",", "very", "image"]:
            self.assertFalse(fn(w, coco_words, set(), mode="coco_only"), f"Should NOT trigger on {w!r}")


try:
    import torch
    import ilvad_plus as ip

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this local Python; full tensor tests run on Colab/3090")
class TestILVADPlusTensorInvariants(unittest.TestCase):
    def _make_attn_row(self, H=8, S=64, img_start=4, img_end=44):
        torch.manual_seed(42)
        logits = torch.randn(H, S)
        return torch.softmax(logits, dim=-1), img_start, img_end

    def test_mass_preserving_even_at_extreme_alpha(self):
        row, s, e = self._make_attn_row()
        V = e - s
        s_hat = torch.zeros(V)
        s_hat[[2, 5, 11]] = 1.0
        sel_v = torch.tensor([0, 1, 2, 3])
        sel_t = torch.tensor([4, 5, 6, 7])
        txt_mult = torch.linspace(0.3, 1.3, row.shape[-1] - e)

        orig_vis_mass = row[sel_v, s:e].sum(dim=-1)
        orig_txt_mass = row[sel_v, e:].sum(dim=-1)

        # Even at alpha=20.0 (where official exp(20) = 4.85e8 crushes text!), bounded_mp preserves text & visual mass!
        out_mp = ip.apply_visual_tilting_row(
            row, s, e, s_hat, sel_v,
            alpha=20.0, tilting_mode="bounded_mp", vis_interp=0.9,
            vis_mass_gain=1.0, perp_floor_ratio=0.35,
            selected_heads_txt=sel_t, text_multipliers=txt_mult,
        )
        self.assertTrue(torch.isfinite(out_mp).all())
        self.assertTrue(torch.allclose(out_mp.sum(dim=-1), torch.ones(row.shape[0]), atol=1e-5))
        self.assertTrue(torch.allclose(out_mp[sel_v, s:e].sum(dim=-1), orig_vis_mass, atol=1e-4))
        self.assertTrue(torch.allclose(out_mp[sel_v, e:].sum(dim=-1), orig_txt_mass, atol=1e-4))
        # Evidence tokens must strictly gain mass relative to original
        self.assertGreater(out_mp[sel_v, s + 2].mean().item(), row[sel_v, s + 2].mean().item())

        # Contrast: official mode at alpha=20 destroys text mass!
        out_off = ip.apply_visual_tilting_row(
            row, s, e, s_hat, sel_v,
            alpha=20.0, tilting_mode="official",
            selected_heads_txt=sel_t, text_multipliers=txt_mult,
        )
        self.assertLess(out_off[sel_v, e:].sum(dim=-1).mean().item(), 1e-4)

    def test_sink_damping_reclaims_mass(self):
        row, s, e = self._make_attn_row()
        V = e - s
        s_hat = torch.zeros(V)
        s_hat[3] = 1.0
        sink_mask = torch.zeros(V, dtype=torch.bool)
        sink_mask[0] = True
        sel_v = torch.tensor([0, 1, 2, 3])
        out = ip.apply_visual_tilting_row(
            row, s, e, s_hat, sel_v,
            alpha=5.0, tilting_mode="bounded_mp", sink_mask=sink_mask, sink_damp=0.05,
        )
        # Sink token mass drops sharply while total visual mass stays conserved
        self.assertLess(out[sel_v, s + 0].mean().item(), row[sel_v, s + 0].mean().item() * 0.3)
        self.assertTrue(torch.allclose(out[sel_v, s:e].sum(dim=-1), row[sel_v, s:e].sum(dim=-1), atol=1e-4))

    def test_kv_slice_rollback_exactness(self):
        # Tuple cache round-trip check
        pkv = tuple((torch.randn(1, 4, 10, 8), torch.randn(1, 4, 10, 8)) for _ in range(3))
        saved = ip.save_last_kv_slice(pkv)
        cropped = ip.crop_cache_inplace(pkv, 9)
        self.assertEqual(ip.get_cache_seq_len(cropped), 9)
        # Append corrupted last token then restore clean slice
        corrupted = tuple(
            (torch.cat([k, torch.zeros(1, 4, 1, 8)], dim=-2), torch.cat([v, torch.zeros(1, 4, 1, 8)], dim=-2))
            for k, v in cropped
        )
        restored = ip.restore_last_kv_slice(corrupted, saved)
        for (k0, v0), (k1, v1) in zip(pkv, restored):
            self.assertTrue(torch.equal(k0, k1))
            self.assertTrue(torch.equal(v0, v1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
