#!/usr/bin/env python3
"""Memory-safe Sepsis full-read (1000+2000) evaluation + real-metric IVFS replay.

Processes reads in 300-read streaming batches to keep peak RAM < 2 GB, then combines
all real HG002 (384) and Sepsis (3000) measurements into real-metric-backed IVFS
energy, latency, and throughput tables.
"""

import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO))

from util import load_model as load_legacy_model  # noqa: E402
from inference import load_model as load_standalone_model  # noqa: E402
from aligned_early_exit_mixer import MIXER_PRESETS  # noqa: E402
import ivfs_codesign_analysis as ica  # noqa: E402
from eval_real_benchmarks import (  # noqa: E402
    ExactINT32PureMixerGPU,
    align_batched_models_paf,
    decode_all_reads,
    eval_sepsis_2d_batched,
    load_reads,
    load_trained_qat_model,
    run_aligned_model_on_reads,
    run_standard_model_on_reads,
)

RUNS_DIR = Path("/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/mixer_runs")
HUMAN49 = "/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/fast5/human2/49"
SEPSIS_DIR = "/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/fast5/sepsis-bacteria"
BACT_MMI = "/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/bacterial.mmi"
MINIMAP2 = "/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/minimap2-2.24/minimap2"


def batched_full_decode_standard(model, reads, cs, ov, device, use_amp, beams=(1, 5), read_batch=300):
    out = {bm: {} for bm in beams}
    for s in range(0, len(reads), read_batch):
        sub = reads[s:s + read_batch]
        pr = run_standard_model_on_reads(model, sub, cs, ov, 128, device, use_amp=use_amp)
        for bm in beams:
            seqs = decode_all_reads(pr, beamsize=bm, workers=16)
            for i, seq in enumerate(seqs):
                out[bm][sub[i][0]] = seq
    return out


def batched_full_decode_aligned(model, reads, device, thr, route_exits, beams=(1, 5), read_batch=250):
    out_full = {bm: {} for bm in beams}
    out_ad = {bm: {} for bm in beams}
    ad_blocks_sum = 0.0
    ad_chunks_sum = 0
    for s in range(0, len(reads), read_batch):
        sub = reads[s:s + read_batch]
        res = run_aligned_model_on_reads(
            model, sub, batch_size=128, device=device, use_spu=False,
            conf_thresholds=(thr,), adaptive_exits=route_exits,
        )
        n_sub = len(sub)
        ad_blocks_sum += res["adaptive"][thr]["avg_blocks"] * n_sub
        ad_chunks_sum += n_sub
        for bm in beams:
            s_full = decode_all_reads(res["fixed"][model.config.blocks], beamsize=bm, workers=16)
            s_ad = decode_all_reads(res["adaptive"][thr]["probs"], beamsize=bm, workers=16)
            for i in range(n_sub):
                rid = sub[i][0]
                out_full[bm][rid] = s_full[i]
                out_ad[bm][rid] = s_ad[i]
    return out_full, out_ad, ad_blocks_sum / max(ad_chunks_sum, 1)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    h49_files = sorted(glob.glob(os.path.join(HUMAN49, "*sequencing_run*.fast5")))
    species_dirs = sorted(p for p in glob.glob(os.path.join(SEPSIS_DIR, "*")) if os.path.isdir(p))
    by_sp = [sorted(glob.glob(os.path.join(sp, "*.fast5"))) for sp in species_dirs]
    interleaved_sepsis = [lst[idx] for idx in range(max(len(x) for x in by_sp)) for lst in by_sp if idx < len(lst)]

    sepsis_reads = load_reads(interleaved_sepsis, max_reads=1000, min_len=8000, workers=16)
    human_bg_reads = load_reads(h49_files[500:], max_reads=2000, min_len=8000, workers=16)
    all_reads = sepsis_reads + human_bg_reads
    print(f"Loaded {len(sepsis_reads)} Sepsis + {len(human_bg_reads)} Human bg = {len(all_reads)} reads ({time.time()-t0:.1f}s)", flush=True)

    # Bonito default ground-truth labels on Sepsis reads
    default_model = load_legacy_model(str(REPO / "checkpoints" / "default"), device=str(device), half=True).eval()
    def_seqs = batched_full_decode_standard(default_model, sepsis_reads, 4000, 400, device, True, beams=(1,), read_batch=250)[1]
    def_hits = align_batched_models_paf({"default": def_seqs}, MINIMAP2, BACT_MMI, threads=24, with_cigar=False)["default"]
    true_target_ids = {rid for rid, h in def_hits.items() if h[5] >= 1}
    print(f"Bonito default bacterial-mapped true targets: {len(true_target_ids)} / {len(sepsis_reads)} ({time.time()-t0:.1f}s)", flush=True)
    del default_model
    torch.cuda.empty_cache()

    tiny_model = load_legacy_model(str(REPO / "checkpoints" / "TINYX011"), device=str(device), half=True).eval()
    base_gpu = ExactINT32PureMixerGPU(load_standalone_model("TINYX011_PURE_MIXER_INT8", device="cpu"), device)
    m_b16 = load_trained_qat_model(RUNS_DIR, "aligned_w64_c64_b16", device)
    m_b8 = load_trained_qat_model(RUNS_DIR, "aligned_w64_c128_b8", device)

    # Extra check: Sepsis 2D 6s for b8 @ thr=0.80 & b16 @ thr=0.82 (higher-recall operating points)
    extra_2d_specs = [
        ("aligned_w64_c64_b16_2d_thr0.82_beam1", "aligned", m_b16, 1, 0.82, (8, 12, 16)),
        ("aligned_w64_c64_b16_2d_thr0.80_beam1", "aligned", m_b16, 1, 0.80, (8, 12, 16)),
        ("aligned_w64_c128_b8_2d_thr0.80_beam1", "aligned", m_b8, 1, 0.80, (4, 8)),
        ("aligned_w64_c128_b8_2d_thr0.77_beam1", "aligned", m_b8, 1, 0.77, (4, 8)),
        ("aligned_w64_c64_b16_full_beam1", "aligned", m_b16, 1, None, (8, 12, 16)),
        ("aligned_w64_c128_b8_full_beam1", "aligned", m_b8, 1, None, (4, 8)),
        ("Baseline_PureMixerINT8_beam1", "base_mixer", base_gpu, 1, None, None),
        ("Baseline_PureMixerINT8_beam5", "base_mixer", base_gpu, 5, None, None),
    ]
    sepsis_2d_extra = eval_sepsis_2d_batched(extra_2d_specs, all_reads, true_target_ids, MINIMAP2, BACT_MMI, device, batch_size=128)
    print("\n--- Sepsis 2D 6s Threshold Sweep (beam=1 greedy, 1000 Sepsis + 2000 Human bg) ---", flush=True)
    for lbl, res in sepsis_2d_extra.items():
        r6 = res["progressive"]["mapq>=0"]["6s"]
        r6_5 = res["progressive"]["mapq>=5"]["6s"]
        print(f"  {lbl:<40} avgB={r6['mean_blocks_per_chunk']:4.1f} avgCh={r6['mean_chunks_screened']:.2f} | "
              f"mq>=0 ret={r6['target_retention']*100:5.2f}% FP={r6['bg_fp_rate']*100:5.3f}% ({r6['fp']}) | "
              f"mq>=5 ret={r6_5['target_retention']*100:5.2f}% FP={r6_5['bg_fp_rate']*100:5.3f}% ({r6_5['fp']})", flush=True)

    # Full-Read Sepsis (memory-safe streaming, beam=1 greedy — fast and avoids GIL bottleneck!)
    print("\n--- Sepsis Full-Read Comparison (3000 reads, greedy beam=1, memory-safe) ---", flush=True)
    full_seqs: Dict[str, Dict[str, str]] = {}
    full_meta: Dict[str, dict] = {}

    full_seqs["TINYX011_beam1"] = batched_full_decode_standard(tiny_model, all_reads, 4000, 400, device, True, beams=(1,), read_batch=300)[1]
    print(f"  decoded TINYX011 full ({time.time()-t0:.1f}s)", flush=True)
    full_seqs["Baseline_PureMixerINT8_beam1"] = batched_full_decode_standard(base_gpu, all_reads, 3996, 498, device, False, beams=(1,), read_batch=300)[1]
    print(f"  decoded Baseline PureMixerINT8 full ({time.time()-t0:.1f}s)", flush=True)

    b16_full, b16_ad, b16_avgb = batched_full_decode_aligned(m_b16, all_reads, device, 0.80, (8, 12, 16), beams=(1,), read_batch=250)
    full_seqs["aligned_w64_c64_b16_full_beam1"] = b16_full[1]
    full_meta["aligned_w64_c64_b16_full_beam1"] = {"avg_blocks": 16.0}
    full_seqs["aligned_w64_c64_b16_adaptive_thr0.80_beam1"] = b16_ad[1]
    full_meta["aligned_w64_c64_b16_adaptive_thr0.80_beam1"] = {"avg_blocks": b16_avgb}
    print(f"  decoded aligned_w64_c64_b16 full+adaptive ({time.time()-t0:.1f}s)", flush=True)

    b8_full, b8_ad, b8_avgb = batched_full_decode_aligned(m_b8, all_reads, device, 0.80, (4, 8), beams=(1,), read_batch=250)
    full_seqs["aligned_w64_c128_b8_full_beam1"] = b8_full[1]
    full_meta["aligned_w64_c128_b8_full_beam1"] = {"avg_blocks": 8.0}
    full_seqs["aligned_w64_c128_b8_adaptive_thr0.80_beam1"] = b8_ad[1]
    full_meta["aligned_w64_c128_b8_adaptive_thr0.80_beam1"] = {"avg_blocks": b8_avgb}
    print(f"  decoded aligned_w64_c128_b8 full+adaptive ({time.time()-t0:.1f}s)", flush=True)

    hits_all = align_batched_models_paf(full_seqs, MINIMAP2, BACT_MMI, threads=24, with_cigar=True)
    sepsis_full = {}
    for key, hits in hits_all.items():
        tp0 = sum(1 for rid in true_target_ids if rid in hits and hits[rid][5] >= 0)
        fp0 = sum(1 for rid, _, _ in human_bg_reads if rid in hits and hits[rid][5] >= 0)
        tp5 = sum(1 for rid in true_target_ids if rid in hits and hits[rid][5] >= 5)
        fp5 = sum(1 for rid, _, _ in human_bg_reads if rid in hits and hits[rid][5] >= 5)
        tp20 = sum(1 for rid in true_target_ids if rid in hits and hits[rid][5] >= 20)
        fp20 = sum(1 for rid, _, _ in human_bg_reads if rid in hits and hits[rid][5] >= 20)
        ids = [100.0 * hits[rid][3] / max(hits[rid][4], 1) for rid in true_target_ids if rid in hits and hits[rid][5] >= 20]
        rec = {
            "mean_id_pct": float(np.mean(ids)) if ids else 0.0,
            "mapq0_ret": tp0 / max(len(true_target_ids), 1),
            "mapq0_fp": fp0 / len(human_bg_reads),
            "mapq5_ret": tp5 / max(len(true_target_ids), 1),
            "mapq5_fp": fp5 / len(human_bg_reads),
            "mapq20_ret": tp20 / max(len(true_target_ids), 1),
            "mapq20_fp": fp20 / len(human_bg_reads),
            "fp0_count": fp0, "fp5_count": fp5, "fp20_count": fp20,
        }
        rec.update(full_meta.get(key, {}))
        sepsis_full[key] = rec
        print(f"  {key:<42} id={rec['mean_id_pct']:5.2f}% | "
              f"mq>=0 ret={rec['mapq0_ret']*100:5.2f}% FP={rec['mapq0_fp']*100:5.3f}% ({fp0}/2000) | "
              f"mq>=5 ret={rec['mapq5_ret']*100:5.2f}% FP={rec['mapq5_fp']*100:5.3f}% ({fp5}/2000) | "
              f"mq>=20 ret={rec['mapq20_ret']*100:5.2f}% FP={rec['mapq20_fp']*100:5.3f}% ({fp20}/2000)", flush=True)

    # Real-Metric-Backed IVFS Replay (10%, 1%, 0.1% prevalence)
    print("\n================ REAL-METRIC-BACKED IVFS REPLAY (rate=2/s, 1% & 0.1% Prevalence) ================", flush=True)
    p602, p655, p756, p803, p1005 = (ica.SILICON_POINTS[k] for k in ("0.602V", "0.655V", "0.756V", "0.803V", "1.005V"))
    p655_c = ica.cv2f_conservative_point(p655)
    base_arch = ica.analyze_mixer_architecture("base", 96, 32, 12)
    base_spec = (base_arch["macs"], base_arch["cycles"])
    r_full = ica.replay_ivfs(ica.TRACE, base_spec, ica.DECODE_SPEC, [p803], p803, rate=2.0, full_only=True, proactive_early_exit=False)
    horizon = r_full["horizon_s"]

    ivfs_rows = {}
    eval_points = [
        ("Repo_Baseline_FullRead_2gear", (96, 32, 12), 1.0, 146 / 151, 5 / 157, [p756, p803], p803, False),
        ("b16_FullRead_beam1_0655CV2f", (64, 64, 16), 1.0, sepsis_full["aligned_w64_c64_b16_full_beam1"]["mapq0_ret"], sepsis_full["aligned_w64_c64_b16_full_beam1"]["mapq0_fp"], [p655_c, p803, p1005], p655_c, True),
        ("b8_FullRead_beam1_0655CV2f", (128, 64, 8), 1.0, sepsis_full["aligned_w64_c128_b8_full_beam1"]["mapq0_ret"], sepsis_full["aligned_w64_c128_b8_full_beam1"]["mapq0_fp"], [p655_c, p803, p1005], p655_c, True),
        ("b16_6s_full_beam1_0655CV2f", (64, 64, 16), sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p655_c, True),
        ("b16_6s_full_beam1_0602Sleep", (64, 64, 16), sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p602, True),
        ("b16_2D_thr0.80_beam1_0602Sleep", (64, 64, int(round(sepsis_2d_extra["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_blocks_per_chunk"]))),
         sepsis_2d_extra["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p602, True),
        ("b8_6s_full_beam1_0655CV2f", (128, 64, 8), sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p655_c, True),
        ("b8_6s_full_beam1_0602Sleep", (128, 64, 8), sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p602, True),
        ("b8_2D_thr0.80_beam1_0602Sleep", (128, 64, int(round(sepsis_2d_extra["aligned_w64_c128_b8_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_blocks_per_chunk"]))),
         sepsis_2d_extra["aligned_w64_c128_b8_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS),
         sepsis_2d_extra["aligned_w64_c128_b8_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
         sepsis_2d_extra["aligned_w64_c128_b8_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"], [p655_c, p803, p1005], p602, True),
    ]
    for prev in (0.01, 0.001):
        print(f"\n--- Prevalence {prev*100:.1f}% (Full Decode Baseline = {r_full['mj_per_read']:.2f} mJ/read) ---", flush=True)
        ivfs_rows[f"{prev*100:.1f}%"] = {}
        for name, (C, W, B), sfrac, ret, fp, gears, ig, proact in eval_points:
            arch = ica.analyze_mixer_architecture(name, C, W, B)
            tr, adm = ica.make_prevalence_trace(prev, target_retention=ret, fp_rate=fp)
            r = ica.replay_ivfs(tr, (arch["macs"], arch["cycles"]), ica.DECODE_SPEC, gears, ig,
                                rate=2.0, screen_frac=sfrac, proactive_early_exit=proact, fixed_horizon=horizon)
            ivfs_rows[f"{prev*100:.1f}%"][name] = {
                "ret": ret, "fp": fp, "admit": adm, "sfrac": sfrac,
                "mj_per_read": r["mj_per_read"], "active_mj": r["active_mj_per_read"], "idle_mj": r["idle_mj_per_read"],
                "vs_full": r_full["mj_per_read"] / r["mj_per_read"],
            }
            print(f"  {name:<34} ret={ret*100:5.2f}% FP={fp*100:5.3f}% adm={adm*100:5.2f}% -> "
                  f"{r['mj_per_read']:6.2f} mJ (act={r['active_mj_per_read']:5.2f}, idle={r['idle_mj_per_read']:5.2f}) | {r_full['mj_per_read']/r['mj_per_read']:6.1f}x vs full", flush=True)

    out_path = THIS_DIR / "sepsis_full_and_ivfs_results.json"
    out_path.write_text(json.dumps({
        "sepsis_2d_extra": sepsis_2d_extra,
        "sepsis_full_beam1": sepsis_full,
        "ivfs_real": ivfs_rows,
    }, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
