#!/usr/bin/env python3
"""Evaluate trained 64x64-aligned multi-exit INT8 Mixers on real HG002 & Sepsis benchmarks.

Zero train/test leakage: models were trained strictly on human folders 41 & 44 (dev on 47).
Benchmarks:
  1. HG002 384-Read Protocol (human2/49, exact match to main:README.md):
       - Whole-genome GRCh38 identity & MAPQ>=20 aligned reads
       - Odd-autosome target-panel retention & background FP rate
       - Full-depth vs. elastic-depth early-exit (~50%-65% compute), beam=5 vs. greedy beam=1,
         and Float Softmax vs. RHB-Lite SPU 8-segment Softmax.
  2. Real Clinical Sepsis vs. Human Background (zero-shot cross-species, 1000 + 2000 reads):
       - Full-read filtering and 2D streaming early-exit (1s / 2s / 4s / 6s prefix-only norm x elastic depth)
       - Target retention, background FP rate (MAPQ>=0 / 5 / 20), and mean compute fraction.
  3. Real-Metric-Backed IVFS Energy & Throughput Replay.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from fast_ctc_decode import beam_search, viterbi_search

THIS_DIR = Path(__file__).resolve().parent
REPO = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO))

from util import chunk as bonito_chunk, load_model as load_legacy_model, stitch as bonito_stitch  # noqa: E402
from inference import load_model as load_standalone_model  # noqa: E402
from prepare_hg002_dataset import FastaIndex, med_mad, trim_signal  # noqa: E402
from aligned_early_exit_mixer import (  # noqa: E402
    MIXER_PRESETS,
    AlignedMultiExitMixerQAT,
    create_aligned_mixer,
)
import ivfs_codesign_analysis as ica  # noqa: E402

ALPHABET = ["N", "A", "C", "G", "T"]
ODD_AUTOSOMES = {f"chr{i}" for i in range(1, 22, 2)}


class ExactINT32PureMixerGPU(torch.nn.Module):
    """Exact INT32-equivalent GPU wrapper for bundled PureMLPMixerINT8 (weights_2.tar)."""

    def __init__(self, cpu_model: torch.nn.Module, device: torch.device):
        super().__init__()
        self.stride = cpu_model.stride
        self.input_scale = float(cpu_model.input_scale.item())

        def extract_qlinear(mod):
            wq, bq = mod._weight_bias()
            w = wq.dequantize().to(device=device, dtype=torch.float32)
            b = bq.detach().to(device=device, dtype=torch.float32) if bq is not None else None
            return (w, b, float(mod.scale), int(mod.zero_point))

        self.patch = extract_qlinear(cpu_model.patch[0])
        self.blocks = []
        for blk in cpu_model.encoder:
            self.blocks.append({
                "window": blk.window,
                "shift": blk.shift,
                "tok1": extract_qlinear(blk.token_mlp[0]),
                "tok2": extract_qlinear(blk.token_mlp[3]),
                "tsum_s": float(blk.token_sum.scale),
                "ch1": extract_qlinear(blk.channel_mlp[0]),
                "ch2": extract_qlinear(blk.channel_mlp[3]),
                "csum_s": float(blk.channel_sum.scale),
            })
        self.decoder = extract_qlinear(cpu_model.decoder)

    @staticmethod
    def _qlin(x: torch.Tensor, spec) -> torch.Tensor:
        w, b, scale, zp = spec
        y = F.linear(x, w, b)
        if zp == 0:
            y = F.relu(y)
            q = torch.clamp(torch.round(y / scale), 0.0, 255.0)
        else:
            q = torch.clamp(torch.round(y / scale), -128.0, 127.0)
        return q * scale

    @staticmethod
    def _qadd(a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.clamp(torch.round((a + b) / scale), -128.0, 127.0) * scale

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = torch.clamp(torch.round(x / self.input_scale), -128.0, 127.0) * self.input_scale
        patches = F.pad(xq, (0, -xq.size(-1) % self.stride)).reshape(xq.size(0), -1, self.stride)
        h = self._qlin(patches, self.patch)
        for blk in self.blocks:
            batch, frames, channels = h.shape
            w_len, shift = blk["window"], blk["shift"]
            right = (-frames - shift) % w_len
            padded = F.pad(h, (0, 0, shift, right))
            windows = padded.reshape(batch, -1, w_len, channels).transpose(2, 3)
            t1 = self._qlin(windows, blk["tok1"])
            t2 = self._qlin(t1, blk["tok2"])
            mixed = t2.transpose(2, 3).reshape(batch, -1, channels)[:, shift:shift + frames]
            h = self._qadd(h, mixed, blk["tsum_s"])
            c1 = self._qlin(h, blk["ch1"])
            c2 = self._qlin(c1, blk["ch2"])
            h = self._qadd(h, c2, blk["csum_s"])
        logits = self._qlin(h, self.decoder)
        return F.softmax(logits, dim=-1).unsqueeze(1)


def _read_fast5_raw_worker(args: Tuple[str, int]) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    path, min_len = args
    try:
        with h5py.File(path, "r") as fh:
            ch = fh["UniqueGlobalKey/channel_id"].attrs
            offset = float(ch["offset"])
            scaling = float(ch["range"]) / float(ch["digitisation"])
            reads_grp = fh["Raw/Reads"]
            read_key = next(iter(reads_grp.keys()))
            read_grp = reads_grp[read_key]
            read_id = read_grp.attrs.get("read_id", Path(path).stem)
            if isinstance(read_id, (bytes, np.bytes_)):
                read_id = read_id.decode("ascii")
            raw = read_grp["Signal"][:]
    except Exception:
        return None
    scaled = np.asarray(scaling * (raw + offset), dtype=np.float32)
    if len(scaled) < min_len:
        return None
    t_start = trim_signal(scaled[:8000])
    scaled = scaled[t_start:]
    if len(scaled) < min_len or not np.isfinite(scaled).all():
        return None
    med, mad = med_mad(scaled)
    norm = ((scaled - med) / mad).astype(np.float32)
    if not np.isfinite(norm).all():
        return None
    return str(read_id), norm, scaled


def load_reads(paths: Sequence[str], max_reads: int, min_len: int = 8000, workers: int = 16):
    reads = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_read_fast5_raw_worker, [(p, min_len) for p in paths]):
            if res is not None:
                reads.append(res)
                if len(reads) >= max_reads:
                    break
    return reads


def _decode_worker(args: Tuple[np.ndarray, int]) -> str:
    probs, beam = args
    if beam == 1:
        seq, _ = viterbi_search(probs, ALPHABET, False, 1.0, 0.0)
        return seq
    seq, _ = beam_search(probs, ALPHABET, beam, 1e-3)
    return seq


def decode_all_reads(prob_list: List[np.ndarray], beamsize: int, workers: int = 16) -> List[str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_decode_worker, [(p, beamsize) for p in prob_list]))


def align_batched_models_paf(
    model_seqs: Dict[str, Dict[str, str]],
    minimap2: str,
    ref_mmi: str,
    threads: int = 24,
    with_cigar: bool = True,
) -> Dict[str, Dict[str, Tuple[str, int, int, int, int, int, float]]]:
    """Align ALL models in a SINGLE minimap2 invocation (loads index only ONCE!)."""
    out_hits: Dict[str, Dict[str, Tuple[str, int, int, int, int, int, float]]] = {m: {} for m in model_seqs}
    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "all_models.fasta"
        paf = Path(tmp) / "all_models.paf"
        with open(fa, "w") as fh:
            for mname, seqs in model_seqs.items():
                for rid, seq in seqs.items():
                    if len(seq) >= 50:
                        fh.write(f">{mname}||{rid}\n{seq}\n")
        cmd = [minimap2, "-t", str(threads), "-x", "map-ont", "--secondary=no"]
        if with_cigar:
            cmd.append("-c")
        cmd.extend([ref_mmi, str(fa)])
        with open(paf, "w") as out:
            subprocess.run(cmd, stdout=out, stderr=subprocess.DEVNULL, check=True)
        with open(paf, "r") as fh:
            for line in fh:
                c = line.split("\t")
                if len(c) < 12:
                    continue
                qname = c[0]
                mname, rid = qname.split("||", 1)
                qlen, qstart, qend = int(c[1]), int(c[2]), int(c[3])
                tname = c[5]
                tstart, tend = int(c[7]), int(c[8])
                nmatch, blen, mapq = int(c[9]), int(c[10]), int(c[11])
                qcov = (qend - qstart) / max(qlen, 1)
                d = out_hits[mname]
                prev = d.get(rid)
                if prev is None or (mapq, nmatch) > (prev[5], prev[3]):
                    d[rid] = (tname, tstart, tend, nmatch, blen, mapq, qcov)
    return out_hits


def ensure_odd_autosomes_index(human_fasta: str, minimap2: str, scratch_dir: Path) -> str:
    mmi_path = scratch_dir / "odd_autosomes.mmi"
    if mmi_path.is_file():
        return str(mmi_path)
    fa_path = scratch_dir / "odd_autosomes.fasta"
    print("Building odd-autosomes GRCh38 target panel index (one-time)...", flush=True)
    fai = FastaIndex(human_fasta)
    with open(fa_path, "w") as out:
        for ch in sorted(ODD_AUTOSOMES):
            if ch not in fai.index:
                continue
            length = fai.index[ch][0]
            seq = fai.fetch(ch, 0, length)
            out.write(f">{ch}\n")
            for i in range(0, len(seq), 80):
                out.write(seq[i:i + 80] + "\n")
    fai.close()
    subprocess.run([minimap2, "-t", "24", "-x", "map-ont", "-d", str(mmi_path), str(fa_path)],
                   stderr=subprocess.DEVNULL, check=True)
    fa_path.unlink(missing_ok=True)
    return str(mmi_path)


@torch.no_grad()
def run_standard_model_on_reads(
    model: torch.nn.Module,
    reads: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    chunksize: int,
    overlap: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool = False,
) -> List[np.ndarray]:
    all_chunks = []
    meta = []
    offset = 0
    for _, sig, _ in reads:
        chs = bonito_chunk(torch.from_numpy(sig), chunksize, overlap)
        n_ch = chs.size(0)
        meta.append((offset, offset + n_ch, len(sig)))
        offset += n_ch
        all_chunks.append(chs)
    stacked = torch.cat(all_chunks, dim=0)
    out_chunks = []
    for s in range(0, stacked.size(0), batch_size):
        xb = stacked[s:s + batch_size].unsqueeze(2).to(device)
        if use_amp:
            xb = xb.half()
            with torch.cuda.amp.autocast():
                pr = model(xb)[:, 0].float().half().cpu()
        else:
            pr = model(xb)[:, 0].float().half().cpu()
        out_chunks.append(pr)
    all_probs = torch.cat(out_chunks, dim=0)
    return [
        bonito_stitch(all_probs[st:en].float(), chunksize, overlap, sig_len, model.stride).numpy().astype(np.float32)
        for st, en, sig_len in meta
    ]


@torch.no_grad()
def run_aligned_model_on_reads(
    model: AlignedMultiExitMixerQAT,
    reads: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    batch_size: int,
    device: torch.device,
    use_spu: bool = False,
    conf_thresholds: Sequence[float] = (0.76, 0.79, 0.81, 0.83, 0.85),
    adaptive_exits: Optional[Tuple[int, ...]] = None,
) -> Dict[str, object]:
    model.eval()
    prev_spu = model.use_spu_softmax
    model.use_spu_softmax = use_spu
    chunksize = model.config.chunksize
    overlap = model.config.overlap
    exits = model.config.exit_blocks
    route_exits = adaptive_exits or exits

    all_chunks = []
    meta = []
    offset = 0
    for _, sig, _ in reads:
        chs = bonito_chunk(torch.from_numpy(sig), chunksize, overlap)
        n_ch = chs.size(0)
        meta.append((offset, offset + n_ch, len(sig)))
        offset += n_ch
        all_chunks.append(chs)
    stacked = torch.cat(all_chunks, dim=0)
    n_tot = stacked.size(0)

    exit_probs: Dict[int, List[torch.Tensor]] = {b: [] for b in exits}
    exit_confs: Dict[int, List[torch.Tensor]] = {b: [] for b in exits}
    for s in range(0, n_tot, batch_size):
        xb = stacked[s:s + batch_size].unsqueeze(2).to(device)
        outs = model.forward_all_exits(xb, qat=True)
        for b in exits:
            pr = outs[b]["probs"][:, 0].float()
            conf = pr.amax(dim=-1).mean(dim=-1)
            exit_probs[b].append(pr.half().cpu())
            exit_confs[b].append(conf.cpu())

    model.use_spu_softmax = prev_spu
    cat_probs = {b: torch.cat(exit_probs[b], dim=0) for b in exits}
    cat_confs = {b: torch.cat(exit_confs[b], dim=0) for b in exits}

    results: Dict[str, object] = {"fixed": {}, "adaptive": {}}
    for b in exits:
        results["fixed"][b] = [
            bonito_stitch(cat_probs[b][st:en].float(), chunksize, overlap, sig_len, model.stride).numpy().astype(np.float32)
            for st, en, sig_len in meta
        ]

    for thr in conf_thresholds:
        chosen_block = torch.full((n_tot,), route_exits[-1], dtype=torch.int64)
        chosen_prob = cat_probs[route_exits[-1]].clone()
        undecided = torch.ones((n_tot,), dtype=torch.bool)
        for b in route_exits[:-1]:
            hit = undecided & (cat_confs[b] >= thr)
            if hit.any():
                chosen_block[hit] = b
                chosen_prob[hit] = cat_probs[b][hit]
                undecided[hit] = False
        stitched = [
            bonito_stitch(chosen_prob[st:en].float(), chunksize, overlap, sig_len, model.stride).numpy().astype(np.float32)
            for st, en, sig_len in meta
        ]
        avg_b = float(chosen_block.float().mean().item())
        results["adaptive"][thr] = {
            "probs": stitched,
            "avg_blocks": avg_b,
            "compute_fraction": avg_b / model.config.blocks,
            "exit_hist": {b: float((chosen_block == b).float().mean().item()) for b in route_exits},
        }
    return results


def load_trained_qat_model(run_dir: Path, preset: str, device: torch.device) -> AlignedMultiExitMixerQAT:
    model = create_aligned_mixer(preset, use_spu_softmax=False)
    model.fold_bn_()
    ckpt = torch.load(run_dir / preset / "qat_model.pt", map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


def eval_sepsis_2d_batched(
    models_spec: List[Tuple[str, str, torch.nn.Module, int, Optional[float], Optional[Tuple[int, ...]]]],
    reads: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    true_target_ids: set,
    minimap2: str,
    bacterial_mmi: str,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, dict]:
    """Batched 2D progressive prefix evaluation (1s/2s/4s/6s prefix-only norm) with ONE minimap2 call."""
    budgets = [("1s", 1, 3996), ("2s", 2, 7494), ("4s", 4, 14490), ("6s", 7, 24984)]
    all_model_seqs: Dict[str, Dict[str, str]] = {}
    avg_blocks_map: Dict[Tuple[str, str], float] = {}

    # Pre-build streaming-realistic prefix-only normalized signals once per budget
    prefix_reads_by_budget = {}
    for b_lbl, _, max_samp in budgets:
        pr_reads = []
        for rid, _, raw_trimmed in reads:
            seg = raw_trimmed[:min(len(raw_trimmed), max_samp)]
            med, mad = med_mad(seg)
            norm = ((seg - med) / mad).astype(np.float32)
            pr_reads.append((rid, norm, seg))
        prefix_reads_by_budget[b_lbl] = pr_reads

    # Group by (kind, model_id, thr) so we only run GPU inference once per model per budget!
    prob_cache: Dict[Tuple[str, str, Optional[float]], Tuple[List[np.ndarray], float]] = {}
    for m_label, kind, mod, bm, thr, route_exits in models_spec:
        for b_lbl, _, _ in budgets:
            ckey = (b_lbl, str(id(mod)), thr)
            if ckey not in prob_cache:
                pr_reads = prefix_reads_by_budget[b_lbl]
                if kind == "aligned":
                    out = run_aligned_model_on_reads(
                        mod, pr_reads, batch_size=batch_size, device=device,
                        use_spu=False, conf_thresholds=(thr,) if thr is not None else (),
                        adaptive_exits=route_exits,
                    )
                    if thr is not None:
                        prob_cache[ckey] = (out["adaptive"][thr]["probs"], out["adaptive"][thr]["avg_blocks"])
                    else:
                        prob_cache[ckey] = (out["fixed"][mod.config.blocks], float(mod.config.blocks))
                else:
                    cs, ov = (4000, 400) if kind == "tinyx011" else (3996, 498)
                    plist = run_standard_model_on_reads(
                        mod, pr_reads, chunksize=cs, overlap=ov,
                        batch_size=batch_size, device=device, use_amp=(kind == "tinyx011"),
                    )
                    prob_cache[ckey] = (plist, 12.0)

            plist, avg_b = prob_cache[ckey]
            seqs = decode_all_reads(plist, beamsize=bm, workers=16)
            all_model_seqs[f"{m_label}@{b_lbl}"] = {reads[i][0]: seqs[i] for i in range(len(reads))}
            avg_blocks_map[(m_label, b_lbl)] = avg_b

    t_aln = time.time()
    all_hits = align_batched_models_paf(all_model_seqs, minimap2, bacterial_mmi, threads=24, with_cigar=False)
    print(f"  Batched Sepsis 2D minimap2 alignment ({len(all_model_seqs)} sets x {len(reads)} reads) done in {time.time()-t_aln:.1f}s", flush=True)

    all_ids = [r[0] for r in reads]
    n_targets = sum(1 for rid in all_ids if rid in true_target_ids)
    n_bg = len(all_ids) - n_targets

    out_summary: Dict[str, dict] = {}
    for m_label, _, mod, _, _, _ in models_spec:
        prog = {}
        for mapq_min in (0, 5, 20):
            admitted = set()
            chunks_used: Dict[str, int] = {}
            rows = {}
            for b_lbl, n_ch, _ in budgets:
                hits = all_hits[f"{m_label}@{b_lbl}"]
                avg_b = avg_blocks_map[(m_label, b_lbl)]
                for rid in all_ids:
                    if rid in admitted:
                        continue
                    chunks_used[rid] = n_ch
                    h = hits.get(rid)
                    if h is not None and h[5] >= mapq_min:
                        admitted.add(rid)
                tp = sum(1 for rid in admitted if rid in true_target_ids)
                fp = sum(1 for rid in admitted if rid not in true_target_ids)
                rows[b_lbl] = {
                    "target_retention": tp / max(n_targets, 1),
                    "bg_fp_rate": fp / max(n_bg, 1),
                    "bg_rejection": 1.0 - fp / max(n_bg, 1),
                    "tp": tp,
                    "fp": fp,
                    "mean_chunks_screened": float(np.mean(list(chunks_used.values()))),
                    "mean_blocks_per_chunk": float(avg_b),
                }
            prog[f"mapq>={mapq_min}"] = rows
        out_summary[m_label] = {"n_targets": n_targets, "n_bg": n_bg, "progressive": prog}
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/mixer_runs")
    ap.add_argument("--scratch-dir", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch")
    ap.add_argument("--human49-dir", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/fast5/human2/49")
    ap.add_argument("--sepsis-dir", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/fast5/sepsis-bacteria")
    ap.add_argument("--human-mmi", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/human.mmi")
    ap.add_argument("--human-fasta", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/human.fasta")
    ap.add_argument("--bacterial-mmi", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/bacterial.mmi")
    ap.add_argument("--minimap2", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/minimap2-2.24/minimap2")
    ap.add_argument("--presets", nargs="+", default=["aligned_w64_c64_b16", "aligned_w64_c128_b8"])
    ap.add_argument("--sepsis-targets", type=int, default=1000)
    ap.add_argument("--sepsis-bg", type=int, default=2000)
    ap.add_argument("--out-json", default="experiments/mixer_codesign/real_benchmark_results.json")
    args = ap.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = Path(args.runs_dir)
    scratch_dir = Path(args.scratch_dir)
    odd_mmi = ensure_odd_autosomes_index(args.human_fasta, args.minimap2, scratch_dir)

    # =========================================================================
    # BENCHMARK 1: HG002 384-Read Exact Protocol (human2/49)
    # =========================================================================
    print("\n================ BENCHMARK 1: HG002 384-Read Held-Out Pilot ================", flush=True)
    h49_files = sorted(glob.glob(os.path.join(args.human49_dir, "*sequencing_run*.fast5")))
    hg_reads = load_reads(h49_files, max_reads=384, min_len=8000, workers=16)
    print(f"Loaded {len(hg_reads)} HG002 reads from human2/49", flush=True)

    # Collect all models' sequences first, then run ONE batched minimap2 on human.mmi and ONE on odd_autosomes.mmi
    hg_model_seqs: Dict[str, Dict[str, str]] = {}
    hg_model_meta: Dict[str, dict] = {}

    default_model = load_legacy_model(str(REPO / "checkpoints" / "default"), device=str(device), half=True).eval()
    def_probs = run_standard_model_on_reads(default_model, hg_reads, 4000, 400, 64, device, use_amp=True)
    def_seqs = decode_all_reads(def_probs, beamsize=5, workers=16)
    hg_model_seqs["Bonito_default"] = {hg_reads[i][0]: def_seqs[i] for i in range(len(hg_reads))}
    print(f"  [1/5] Bonito default decoded ({time.time()-t_start:.1f}s)", flush=True)

    tiny_model = load_legacy_model(str(REPO / "checkpoints" / "TINYX011"), device=str(device), half=True).eval()
    tiny_probs = run_standard_model_on_reads(tiny_model, hg_reads, 4000, 400, 128, device, use_amp=True)
    for bm in (5, 1):
        seqs = decode_all_reads(tiny_probs, beamsize=bm, workers=16)
        hg_model_seqs[f"TINYX011_beam{bm}"] = {hg_reads[i][0]: seqs[i] for i in range(len(hg_reads))}
    print(f"  [2/5] TINYX011 decoded ({time.time()-t_start:.1f}s)", flush=True)

    base_cpu = load_standalone_model("TINYX011_PURE_MIXER_INT8", device="cpu")
    base_gpu = ExactINT32PureMixerGPU(base_cpu, device)
    base_probs = run_standard_model_on_reads(base_gpu, hg_reads, 3996, 498, 64, device, use_amp=False)
    for bm in (5, 1):
        seqs = decode_all_reads(base_probs, beamsize=bm, workers=16)
        hg_model_seqs[f"Baseline_PureMixerINT8_W32C96B12_beam{bm}"] = {hg_reads[i][0]: seqs[i] for i in range(len(hg_reads))}
    print(f"  [3/5] Baseline PureMixerINT8 decoded ({time.time()-t_start:.1f}s)", flush=True)

    trained_models: Dict[str, AlignedMultiExitMixerQAT] = {}
    chosen_adaptive_thr: Dict[str, float] = {}
    chosen_route_exits: Dict[str, Tuple[int, ...]] = {}

    for preset in args.presets:
        m = load_trained_qat_model(runs_dir, preset, device)
        trained_models[preset] = m
        # For 16-block model, route adaptive early-exit across {8, 12, 16} (exit 4 is too shallow for k=15 seeding);
        # for 8-block model, route across {4, 8}.
        route_exits = tuple(b for b in m.config.exit_blocks if b >= 8) if m.config.blocks >= 16 else m.config.exit_blocks
        chosen_route_exits[preset] = route_exits
        thrs = (0.74, 0.77, 0.80, 0.82, 0.85)
        out = run_aligned_model_on_reads(
            m, hg_reads, batch_size=64, device=device, use_spu=False,
            conf_thresholds=thrs, adaptive_exits=route_exits,
        )
        for b in m.config.exit_blocks:
            for bm in (5, 1):
                key = f"{preset}_exit{b}_beam{bm}"
                seqs = decode_all_reads(out["fixed"][b], beamsize=bm, workers=16)
                hg_model_seqs[key] = {hg_reads[i][0]: seqs[i] for i in range(len(hg_reads))}
                hg_model_meta[key] = {"avg_blocks": float(b), "compute_fraction": b / m.config.blocks}

        # Pick adaptive threshold closest to 60%-65% compute (or lowest >= 50%)
        best_thr = min(thrs, key=lambda t: abs(out["adaptive"][t]["compute_fraction"] - 0.62))
        chosen_adaptive_thr[preset] = best_thr
        for thr in thrs:
            ad = out["adaptive"][thr]
            for bm in ((5, 1) if thr == best_thr else (1,)):
                key = f"{preset}_adaptive_thr{thr:.2f}_beam{bm}"
                seqs = decode_all_reads(ad["probs"], beamsize=bm, workers=16)
                hg_model_seqs[key] = {hg_reads[i][0]: seqs[i] for i in range(len(hg_reads))}
                hg_model_meta[key] = {
                    "threshold": thr,
                    "avg_blocks": ad["avg_blocks"],
                    "compute_fraction": ad["compute_fraction"],
                    "exit_hist": ad["exit_hist"],
                }

        # SPU 8-segment Softmax check on full exit
        out_spu = run_aligned_model_on_reads(m, hg_reads, batch_size=64, device=device, use_spu=True, conf_thresholds=())
        for bm in (5, 1):
            key = f"{preset}_exit{m.config.blocks}_SPU8_beam{bm}"
            seqs = decode_all_reads(out_spu["fixed"][m.config.blocks], beamsize=bm, workers=16)
            hg_model_seqs[key] = {hg_reads[i][0]: seqs[i] for i in range(len(hg_reads))}
            hg_model_meta[key] = {"avg_blocks": float(m.config.blocks), "compute_fraction": 1.0, "spu8_softmax": True}
        print(f"  [aligned] {preset} decoded all exits + adaptive + SPU8 ({time.time()-t_start:.1f}s)", flush=True)

    print(f"Decoded all {len(hg_model_seqs)} HG002 model variants in {time.time()-t_start:.1f}s; running batched minimap2...", flush=True)
    wg_all = align_batched_models_paf(hg_model_seqs, args.minimap2, args.human_mmi, threads=24, with_cigar=True)
    odd_all = align_batched_models_paf(hg_model_seqs, args.minimap2, odd_mmi, threads=24, with_cigar=False)

    # Derive confident ground-truth labels from Bonito default
    ref_labels: Dict[str, str] = {}
    for rid, h in wg_all["Bonito_default"].items():
        tname, _, _, _, blen, mapq, qcov = h
        if mapq >= 30 and blen >= 1000 and qcov >= 0.5:
            ref_labels[rid] = "target" if tname in ODD_AUTOSOMES else "bg"
    targets = [rid for rid, lbl in ref_labels.items() if lbl == "target"]
    bgs = [rid for rid, lbl in ref_labels.items() if lbl == "bg"]
    print(f"Confident reference labels (Bonito default): {len(ref_labels)} ({len(targets)} odd-autosome targets, {len(bgs)} background)", flush=True)

    base_wg_b5 = {rid: h for rid, h in wg_all["Baseline_PureMixerINT8_W32C96B12_beam5"].items() if h[5] >= 20}
    hg_results: Dict[str, dict] = {}
    for key in hg_model_seqs:
        if key == "Bonito_default":
            continue
        wg_hits = {rid: h for rid, h in wg_all[key].items() if h[5] >= 20}
        odd_hits = odd_all[key]
        idents = [100.0 * h[3] / max(h[4], 1) for h in wg_hits.values()]
        tp = sum(1 for rid in targets if rid in odd_hits and odd_hits[rid][5] >= 20)
        fp = sum(1 for rid in bgs if rid in odd_hits and odd_hits[rid][5] >= 20)
        paired = []
        for rid, h in wg_hits.items():
            bh = base_wg_b5.get(rid)
            if bh is not None and bh[0] == h[0] and min(h[2], bh[2]) > max(h[1], bh[1]):
                paired.append(100.0 * h[3] / max(h[4], 1) - 100.0 * bh[3] / max(bh[4], 1))
        rec = {
            "wg_mapq20_count": len(wg_hits),
            "wg_total": len(hg_reads),
            "mean_identity_pct": float(np.mean(idents)) if idents else 0.0,
            "median_identity_pct": float(np.median(idents)) if idents else 0.0,
            "paired_vs_base_n": len(paired),
            "paired_vs_base_delta_pp": float(np.mean(paired)) if paired else 0.0,
            "target_kept": tp,
            "target_total": len(targets),
            "target_retention": tp / max(len(targets), 1),
            "bg_kept": fp,
            "bg_total": len(bgs),
            "bg_fp_rate": fp / max(len(bgs), 1),
        }
        rec.update(hg_model_meta.get(key, {}))
        hg_results[key] = rec
        extra = f" avgB={rec['avg_blocks']:.1f}({rec['compute_fraction']*100:.0f}%)" if "avg_blocks" in rec else ""
        print(f"  {key:<48}{extra:<16} id={rec['mean_identity_pct']:5.2f}% (dBase {rec['paired_vs_base_delta_pp']:+5.2f}pp) "
              f"mapq20={rec['wg_mapq20_count']:3d}/384 ret={tp:3d}/{len(targets)} ({rec['target_retention']*100:5.2f}%) "
              f"FP={fp:2d}/{len(bgs)} ({rec['bg_fp_rate']*100:4.2f}%)", flush=True)

    # =========================================================================
    # BENCHMARK 2: Zero-Shot Sepsis (1000) + Human Background (2000) = 3000 Reads
    # =========================================================================
    print(f"\n================ BENCHMARK 2: Zero-Shot Sepsis ({args.sepsis_targets}) + Human ({args.sepsis_bg}) ================", flush=True)
    species_dirs = sorted(p for p in glob.glob(os.path.join(args.sepsis_dir, "*")) if os.path.isdir(p))
    by_sp = [sorted(glob.glob(os.path.join(sp, "*.fast5"))) for sp in species_dirs]
    interleaved_sepsis = []
    for idx in range(max(len(x) for x in by_sp)):
        for lst in by_sp:
            if idx < len(lst):
                interleaved_sepsis.append(lst[idx])
    sepsis_reads = load_reads(interleaved_sepsis, max_reads=args.sepsis_targets, min_len=8000, workers=16)
    human_bg_reads = load_reads(h49_files[500:], max_reads=args.sepsis_bg, min_len=8000, workers=16)
    all_sep_reads = sepsis_reads + human_bg_reads
    print(f"Loaded {len(sepsis_reads)} Sepsis + {len(human_bg_reads)} Human bg = {len(all_sep_reads)} reads", flush=True)

    # Ground-truth bacterial target labels via Bonito default
    def_sep_probs = run_standard_model_on_reads(default_model, sepsis_reads, 4000, 400, 64, device, use_amp=True)
    def_sep_seqs = decode_all_reads(def_sep_probs, beamsize=1, workers=16)
    def_sep_hits = align_batched_models_paf(
        {"default": {sepsis_reads[i][0]: def_sep_seqs[i] for i in range(len(sepsis_reads))}},
        args.minimap2, args.bacterial_mmi, threads=24, with_cigar=False,
    )["default"]
    true_target_ids = {rid for rid, h in def_sep_hits.items() if h[5] >= 1}
    print(f"Bonito default bacterial-mapped true targets: {len(true_target_ids)} / {len(sepsis_reads)}", flush=True)

    # 2A. 2D Streaming Early-Exit (1s / 2s / 4s / 6s prefix-only norm x elastic depth x beam=1/5)
    models_2d = [
        ("TINYX011_beam5", "tinyx011", tiny_model, 5, None, None),
        ("TINYX011_beam1", "tinyx011", tiny_model, 1, None, None),
        ("Baseline_PureMixerINT8_beam5", "base_mixer", base_gpu, 5, None, None),
        ("Baseline_PureMixerINT8_beam1", "base_mixer", base_gpu, 1, None, None),
    ]
    for preset in args.presets:
        m = trained_models[preset]
        thr = chosen_adaptive_thr[preset]
        re = chosen_route_exits[preset]
        models_2d.extend([
            (f"{preset}_full_beam5", "aligned", m, 5, None, re),
            (f"{preset}_full_beam1", "aligned", m, 1, None, re),
            (f"{preset}_2d_adaptive_thr{thr:.2f}_beam5", "aligned", m, 5, thr, re),
            (f"{preset}_2d_adaptive_thr{thr:.2f}_beam1", "aligned", m, 1, thr, re),
        ])
    sepsis_2d = eval_sepsis_2d_batched(
        models_2d, all_sep_reads, true_target_ids, args.minimap2, args.bacterial_mmi, device, batch_size=128
    )
    print("\n--- Sepsis 2D Streaming Results (6s budget, 1000 Sepsis + 2000 Human bg) ---", flush=True)
    for m_label, res in sepsis_2d.items():
        r2 = res["progressive"]["mapq>=0"]["2s"]
        r6_0 = res["progressive"]["mapq>=0"]["6s"]
        r6_5 = res["progressive"]["mapq>=5"]["6s"]
        print(f"  {m_label:<44} avgB={r6_0['mean_blocks_per_chunk']:4.1f} | "
              f"2s(mq>=0) ret={r2['target_retention']*100:5.2f}% FP={r2['bg_fp_rate']*100:5.3f}% | "
              f"6s(mq>=0) ret={r6_0['target_retention']*100:5.2f}% FP={r6_0['bg_fp_rate']*100:5.3f}% ({r6_0['fp']}/{res['n_bg']}) | "
              f"6s(mq>=5) ret={r6_5['target_retention']*100:5.2f}% FP={r6_5['bg_fp_rate']*100:5.3f}% ({r6_5['fp']}/{res['n_bg']})",
              flush=True)

    # 2B. Full-Read Sepsis Evaluation (batched ONE minimap2 call)
    print("\n--- Sepsis Full-Read Comparison (1000 targets + 2000 human bg) ---", flush=True)
    sep_full_seqs: Dict[str, Dict[str, str]] = {}
    sep_full_meta: Dict[str, dict] = {}
    for label, kind, mod in [("TINYX011", "tinyx011", tiny_model), ("Baseline_PureMixerINT8", "base_mixer", base_gpu)]:
        cs, ov = (4000, 400) if kind == "tinyx011" else (3996, 498)
        pr = run_standard_model_on_reads(mod, all_sep_reads, cs, ov, 128, device, use_amp=(kind == "tinyx011"))
        for bm in (5, 1):
            seqs = decode_all_reads(pr, beamsize=bm, workers=16)
            sep_full_seqs[f"{label}_beam{bm}"] = {all_sep_reads[i][0]: seqs[i] for i in range(len(all_sep_reads))}
    for preset in args.presets:
        m = trained_models[preset]
        thr = chosen_adaptive_thr[preset]
        re = chosen_route_exits[preset]
        out = run_aligned_model_on_reads(m, all_sep_reads, batch_size=128, device=device, use_spu=False,
                                         conf_thresholds=(thr,), adaptive_exits=re)
        for tag, plist, avg_b in [
            ("full", out["fixed"][m.config.blocks], float(m.config.blocks)),
            (f"adaptive_thr{thr:.2f}", out["adaptive"][thr]["probs"], out["adaptive"][thr]["avg_blocks"]),
        ]:
            for bm in (5, 1):
                key = f"{preset}_{tag}_beam{bm}"
                seqs = decode_all_reads(plist, beamsize=bm, workers=16)
                sep_full_seqs[key] = {all_sep_reads[i][0]: seqs[i] for i in range(len(all_sep_reads))}
                sep_full_meta[key] = {"avg_blocks": avg_b, "compute_fraction": avg_b / m.config.blocks}

    sep_full_hits = align_batched_models_paf(sep_full_seqs, args.minimap2, args.bacterial_mmi, threads=24, with_cigar=True)
    sepsis_full: Dict[str, dict] = {}
    for key, hits in sep_full_hits.items():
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
            "fp0_count": fp0,
            "fp5_count": fp5,
            "fp20_count": fp20,
        }
        rec.update(sep_full_meta.get(key, {}))
        sepsis_full[key] = rec
        print(f"  {key:<42} id={rec['mean_id_pct']:5.2f}% | "
              f"mq>=0 ret={rec['mapq0_ret']*100:5.2f}% FP={rec['mapq0_fp']*100:5.3f}% ({fp0}) | "
              f"mq>=5 ret={rec['mapq5_ret']*100:5.2f}% FP={rec['mapq5_fp']*100:5.3f}% ({fp5}) | "
              f"mq>=20 ret={rec['mapq20_ret']*100:5.2f}% FP={rec['mapq20_fp']*100:5.3f}% ({fp20})", flush=True)

    # =========================================================================
    # BENCHMARK 3: Real-Metric-Backed IVFS Energy & Throughput Replay
    # =========================================================================
    print("\n================ BENCHMARK 3: Real-Metric-Backed IVFS Replay (1% Target Prevalence) ================", flush=True)
    p602 = ica.SILICON_POINTS["0.602V"]
    p655 = ica.SILICON_POINTS["0.655V"]
    p756 = ica.SILICON_POINTS["0.756V"]
    p803 = ica.SILICON_POINTS["0.803V"]
    p1005 = ica.SILICON_POINTS["1.005V"]
    p655_c = ica.cv2f_conservative_point(p655)
    base_arch = ica.analyze_mixer_architecture("base", 96, 32, 12)
    base_spec = (base_arch["macs"], base_arch["cycles"])
    r_full = ica.replay_ivfs(ica.TRACE, base_spec, ica.DECODE_SPEC, [p803], p803, rate=2.0, full_only=True, proactive_early_exit=False)
    horizon = r_full["horizon_s"]

    # Also compute baseline repo energy under real measured Sepsis 6s metrics vs HG002 metrics
    ivfs_real = {}
    for preset in args.presets:
        cfg = MIXER_PRESETS[preset]
        thr = chosen_adaptive_thr[preset]
        for bm in (1, 5):
            s2d = sepsis_2d[f"{preset}_2d_adaptive_thr{thr:.2f}_beam{bm}"]["progressive"]["mapq>=0"]["6s"]
            eff_blocks = max(1, int(round(s2d["mean_blocks_per_chunk"])))
            arch_eff = ica.analyze_mixer_architecture(f"{preset}_eff{eff_blocks}", cfg.channels, cfg.window, eff_blocks)
            spec_eff = (arch_eff["macs"], arch_eff["cycles"])
            prefix_frac = s2d["mean_chunks_screened"] / (ica.TOTAL_CHUNKS / ica.READS)
            tr_1, adm_1 = ica.make_prevalence_trace(0.01, target_retention=s2d["target_retention"], fp_rate=s2d["bg_fp_rate"])
            r_cv2f = ica.replay_ivfs(tr_1, spec_eff, ica.DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                                     rate=2.0, screen_frac=prefix_frac, proactive_early_exit=True, fixed_horizon=horizon)
            r_raw = ica.replay_ivfs(tr_1, spec_eff, ica.DECODE_SPEC, [p655, p803, p1005], p655,
                                    rate=2.0, screen_frac=prefix_frac, proactive_early_exit=True, fixed_horizon=horizon)
            r_sleep = ica.replay_ivfs(tr_1, spec_eff, ica.DECODE_SPEC, [p655_c, p803, p1005], p602,
                                      rate=2.0, screen_frac=prefix_frac, proactive_early_exit=True, fixed_horizon=horizon)
            k = f"{preset}_2d_beam{bm}"
            ivfs_real[k] = {
                "real_sepsis_6s_ret": s2d["target_retention"],
                "real_sepsis_6s_fp": s2d["bg_fp_rate"],
                "real_mean_blocks": s2d["mean_blocks_per_chunk"],
                "real_mean_chunks": s2d["mean_chunks_screened"],
                "admit_rate_1pct": adm_1,
                "mj_per_read_0655_cv2f": r_cv2f["mj_per_read"],
                "mj_per_read_0655_raw": r_raw["mj_per_read"],
                "mj_per_read_0655_cv2f_0602sleep": r_sleep["mj_per_read"],
                "vs_full_0655_cv2f": r_full["mj_per_read"] / r_cv2f["mj_per_read"],
                "vs_full_0602sleep": r_full["mj_per_read"] / r_sleep["mj_per_read"],
            }
            print(f"  {k:<32} ret={s2d['target_retention']*100:5.2f}% FP={s2d['bg_fp_rate']*100:5.3f}% "
                  f"avgB={s2d['mean_blocks_per_chunk']:4.1f} avgCh={s2d['mean_chunks_screened']:.2f} -> "
                  f"0.655V[CV2f]={r_cv2f['mj_per_read']:5.2f}mJ ({r_full['mj_per_read']/r_cv2f['mj_per_read']:4.1f}x) | "
                  f"0.655V[Raw]={r_raw['mj_per_read']:5.2f}mJ | "
                  f"+0.602V sleep={r_sleep['mj_per_read']:4.2f}mJ ({r_full['mj_per_read']/r_sleep['mj_per_read']:5.1f}x)",
                  flush=True)

    payload = {
        "hg002_384": hg_results,
        "sepsis_2d_3000": sepsis_2d,
        "sepsis_full_3000": sepsis_full,
        "ivfs_real_1pct": ivfs_real,
        "chosen_adaptive_thr": chosen_adaptive_thr,
        "chosen_route_exits": {k: list(v) for k, v in chosen_route_exits.items()},
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nALL BENCHMARKS DONE in {time.time()-t_start:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
