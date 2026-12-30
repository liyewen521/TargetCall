#!/usr/bin/env python3
"""Verification suite for IVFS co-design analysis and aligned multi-exit INT8 Mixers."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import ivfs_codesign_analysis as ica
from aligned_early_exit_mixer import (
    MIXER_PRESETS,
    MultiExitFilteringLoss,
    Progressive2DScreener,
    create_aligned_mixer,
    export_packed_int8,
    export_rhblite_onnx,
    greedy_ctc_decode,
    spu_softmax_int8_ste,
)


class TestIVFSCodesignAnalysis(unittest.TestCase):
    def test_exact_baseline_reproduction(self):
        ica.self_check()

    def test_64x64_alignment_gains(self):
        base = ica.analyze_mixer_architecture("base", channels=96, window=32, blocks=12)
        deep16 = ica.analyze_mixer_architecture("deep16", channels=64, window=64, blocks=16)
        wide8 = ica.analyze_mixer_architecture("wide8", channels=128, window=64, blocks=8)
        wide12 = ica.analyze_mixer_architecture("wide12", channels=128, window=64, blocks=12)

        self.assertGreater(deep16["util_pct"], 97.0)
        self.assertGreater(wide8["util_pct"], 96.0)
        self.assertEqual(deep16["token_util_pct"], 100.0)
        self.assertEqual(deep16["channel_util_pct"], 100.0)
        self.assertGreater(base["cycles"] / deep16["cycles"], 2.5)
        # Wide12 has ~2x MACs and ~2x params yet still executes in fewer cycles than baseline.
        self.assertGreater(wide12["macs"], 2.0 * base["macs"])
        self.assertLess(wide12["cycles"], base["cycles"])
        self.assertLess(wide12["sram_pct"], 25.0)

    def test_multigear_ivfs_beats_repo_and_pmic(self):
        report = ica.run_full_report(rate=2.0, pmic_switch_ms=5.0)
        c1 = report["prevalence"]["1.0%"]["cases"]
        self.assertLess(
            c1["aligned_exit50_fp03_ivfs10us_0655_cv2f"]["mj_per_read"],
            c1["repo_baseline_2gear"]["mj_per_read"] / 2.5,
        )
        self.assertLess(
            c1["2d_prefix6s_exit50_ivfs10us_0655_cv2f_0602sleep"]["mj_per_read"],
            5.0,
        )
        # At high arrival rate (20 reads/s), 10us IVFS eliminates all deadline misses
        # while repo baseline misses half the batches.
        row_20 = next(r for r in report["stress_1pct"] if r["rate"] == 20)
        self.assertGreater(row_20["repo_2gear"]["late_batches"], 5)
        self.assertEqual(row_20["ivfs_10us_aligned_exit50"]["late_batches"], 0)
        self.assertLessEqual(
            row_20["ivfs_10us_aligned_exit50"]["mj_per_read"],
            row_20["pmic_5ms"]["mj_per_read"],
        )
        # In per-read ReadUntil streaming (waking from 0.602V retention per read),
        # 10us on-chip IVFS dramatically outperforms 5ms off-chip PMIC DVFS.
        ru_30 = next(r for r in report["readuntil_ivfs_vs_pmic_1pct"] if r["rate"] == 30)
        ru_50 = next(r for r in report["readuntil_ivfs_vs_pmic_1pct"] if r["rate"] == 50)
        self.assertEqual(ru_30["ivfs_10us"]["late_reads"], 0)
        self.assertLess(ru_30["ivfs_10us"]["mj_per_read"] * 3.0, ru_30["pmic_5ms"]["mj_per_read"])
        self.assertEqual(ru_50["ivfs_10us"]["late_reads"], 0)
        self.assertGreater(ru_50["pmic_5ms"]["late_reads"], 0)
        self.assertLess(ru_50["ivfs_10us"]["mj_per_read"] * 10.0, ru_50["pmic_5ms"]["mj_per_read"])


class TestAlignedMultiExitMixer(unittest.TestCase):
    def test_presets_forward_backward_qat_and_spu_ste(self):
        torch.manual_seed(0)
        x = torch.randn(2, 1, 1, 3996)
        targets = torch.randint(1, 5, (2, 120), dtype=torch.long)
        target_lens = torch.tensor([120, 110], dtype=torch.long)

        for preset in ("aligned_w64_c64_b16", "aligned_w64_c128_b8"):
            model = create_aligned_mixer(preset, use_spu_softmax=True)
            model.train()
            criterion = MultiExitFilteringLoss(model.config.exit_blocks)

            # Warmup observer calibration pass + QAT backward pass
            outs = model.forward_all_exits(x, qat=True)
            self.assertEqual(set(outs.keys()), set(model.config.exit_blocks))
            for b, item in outs.items():
                self.assertEqual(item["probs"].shape, (2, 1, 1332, 5))
                self.assertTrue(torch.isfinite(item["probs"]).all())

            loss, metrics = criterion(outs, targets, target_lens)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

            # Verify gradients flow to patch, encoder, exit heads, and learnable blank offsets.
            self.assertIsNotNone(model.patch.linear.weight.grad)
            self.assertIsNotNone(model.encoder[0].tok_fc1.linear.weight.grad)
            for b in model.config.exit_blocks:
                self.assertIsNotNone(model.blank_bias_offset[str(b)].grad)

    def test_spu_softmax_matches_make_mixer_vectors(self):
        sys.path.insert(0, str(THIS_DIR.parent / "cascade_train"))
        from make_mixer_vectors import static_softmax

        torch.manual_seed(42)
        logits = torch.randn(4, 5) * 2.0
        in_scale = 1.0 / 16.0
        out_scale = 1.0 / 128.0
        fields = {
            "sm_matrix_y": 3,
            "sm_matrix_x": 4,
            "tile_mode": 0,
            "spu_op": 0,
            "sm_mode": 0,
            "sm_shift0": 7,
            "sm_shift1": 4,
            "sm_shift2": 2,
        }
        q_logits = np.clip(np.rint(logits.numpy() / in_scale), -128, 127).astype(np.int8)
        ref_codes = static_softmax(q_logits, fields)
        ste_probs = spu_softmax_int8_ste(logits, in_scale=in_scale, out_scale=out_scale, sm_shift2=2)
        got_codes = np.rint(ste_probs.detach().numpy() / out_scale).astype(np.int8)
        np.testing.assert_array_equal(got_codes, ref_codes)

    def test_bn_folding_exact_and_packed_int8_parity(self):
        torch.manual_seed(7)
        for preset in ("aligned_w64_c64_b16", "aligned_w64_c128_b8"):
            model = create_aligned_mixer(preset, use_spu_softmax=False)
            # Run a few calibration passes in train mode to populate BN & pow2 observers
            model.train()
            model.set_observing(True, reset=True)
            for _ in range(3):
                _ = model.forward_all_exits(torch.randn(2, 1, 1, 3996), qat=False)
            model.set_observing(False)
            model.eval()

            x = torch.randn(2, 1, 1, 3996)
            with torch.no_grad():
                float_before = model(x, qat=False)
            model.fold_bn_()
            with torch.no_grad():
                float_after = model(x, qat=False)
            self.assertLess((float_before - float_after).abs().max().item(), 1e-5)

            # Export to native PyTorch packed INT8 and verify quantization contract
            int8_model = export_packed_int8(model)
            for name, mod in int8_model.named_modules():
                if isinstance(mod, torch.nn.quantized.Linear):
                    w, _ = mod._weight_bias()
                    ws = w.q_per_channel_scales()
                    self.assertTrue(torch.allclose(torch.log2(ws), torch.round(torch.log2(ws))))
                    self.assertAlmostEqual(math.log2(mod.scale), round(math.log2(mod.scale)), places=6)
                    if name.endswith(".0"):
                        self.assertEqual(mod.zero_point, 0)
                    else:
                        self.assertEqual(mod.zero_point, 128)

            # 1) Exact INT32 hardware reference on packed weights must match QAT bit-for-bit (<1e-6)
            # 2) Native CPU packed nn.quantized.Linear forward must execute cleanly across all exits
            with torch.no_grad():
                qat_outs = model.forward_all_exits(x, qat=True)
                for b in model.config.exit_blocks:
                    p_qat = qat_outs[b]["probs"]
                    p_ref = int8_model.forward_int32_reference(x, exit_block=b)
                    p_cpu = int8_model(x, exit_block=b)
                    self.assertEqual(p_cpu.shape, (2, 1, 1332, 5))
                    self.assertLess((p_qat - p_ref).abs().max().item(), 1e-6,
                                    f"{preset} exit {b} INT32 reference mismatch")
                    # Allow small tolerance for non-VNNI AVX2 vpmaddubsw 16-bit saturation on dev CPUs
                    self.assertLess((p_qat - p_cpu).abs().mean().item(), 0.05)

    def test_adaptive_early_exit_and_2d_screener(self):
        torch.manual_seed(11)
        model = create_aligned_mixer("aligned_w64_c64_b16")
        model.eval()
        int8_model = export_packed_int8(model)
        x = torch.randn(4, 1, 1, 3996)

        # Low threshold forces early exit at block 4
        res_early = int8_model.forward_adaptive(x, confidence_threshold=0.0)
        self.assertTrue((res_early["exit_layer"] == 4).all())
        self.assertAlmostEqual(res_early["compute_fraction"], 0.25)

        # Impossible threshold forces full depth 16
        res_full = int8_model.forward_adaptive(x, confidence_threshold=1.01)
        self.assertTrue((res_full["exit_layer"] == 16).all())
        self.assertAlmostEqual(res_full["compute_fraction"], 1.0)

        seqs = greedy_ctc_decode(res_early["probs"])
        self.assertEqual(len(seqs), 4)

        # 2D progressive prefix screener stops early on match and respects budget on background
        read_chunks = torch.randn(10, 1, 1, 3996)
        screener_bg = Progressive2DScreener(
            int8_model, matcher_fn=lambda seq: False, max_prefix_chunks=4, confidence_threshold=0.0
        )
        out_bg = screener_bg.screen_read(read_chunks)
        self.assertFalse(out_bg["admitted"])
        self.assertEqual(out_bg["chunks_used"], 4)
        self.assertAlmostEqual(out_bg["compute_fraction_vs_full_read"], (4 * 4) / (10 * 16))

        screener_hit = Progressive2DScreener(
            int8_model, matcher_fn=lambda seq: True, max_prefix_chunks=4, confidence_threshold=0.0
        )
        out_hit = screener_hit.screen_read(read_chunks)
        self.assertTrue(out_hit["admitted"])
        self.assertEqual(out_hit["chunks_used"], 1)

    def test_rhblite_onnx_export_early_and_full_exits(self):
        import onnx

        allowed_ops = {"Gemm", "Add", "Relu", "Reshape", "Transpose", "Pad", "Slice", "Softmax"}
        with tempfile.TemporaryDirectory() as tmp:
            for preset, exit_b in (("aligned_w64_c64_b16", 8), ("aligned_w64_c128_b8", 8)):
                model = create_aligned_mixer(preset)
                model.eval()
                int8_model = export_packed_int8(model)
                out_file = Path(tmp) / f"{preset}_exit{exit_b}.onnx"
                export_rhblite_onnx(int8_model, out_file, exit_block=exit_b, frames=1332)
                loaded = onnx.load(str(out_file))
                ops = {n.op_type for n in loaded.graph.node}
                self.assertTrue(ops.issubset(allowed_ops), f"Unexpected ops: {ops - allowed_ops}")
                gemms = [n for n in loaded.graph.node if n.op_type == "Gemm"]
                # 1 patch + 4*exit_b block Gemms + 1 exit head
                self.assertEqual(len(gemms), 1 + 4 * exit_b + 1)
                for g in gemms:
                    attr_names = {a.name for a in g.attribute}
                    self.assertTrue({"input_scale", "output_scale", "output_bitdepth", "bias_bitdepth"}.issubset(attr_names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
