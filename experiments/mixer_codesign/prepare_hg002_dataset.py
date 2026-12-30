#!/usr/bin/env python3
"""Prepare cached real HG002 training/dev chunks with Bonito default probs + GRCh38 labels.

Uses strictly folders 41 & 44 for training and folder 47 for validation
(completely disjoint from held-out test folder human2/49 and sepsis-bacteria).
Preprocessing matches TargetCall/Bonito fast5.py (trim + med_mad) identically.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.signal import find_peaks
import torch
from fast_ctc_decode import viterbi_search

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from util import load_model  # noqa: E402

ALPHABET = ["N", "A", "C", "G", "T"]
BASE_TO_ID = {"A": 1, "C": 2, "G": 3, "T": 4}
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def med_mad(x: np.ndarray, factor: float = 1.4826) -> Tuple[float, float]:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * factor + float(np.finfo(np.float32).eps)
    return med, mad


def trim_signal(signal: np.ndarray, window_size: int = 40, threshold_factor: float = 2.4, min_elements: int = 3) -> int:
    min_trim = 10
    sig = signal[min_trim:]
    med, mad = med_mad(sig[-(window_size * 100):])
    threshold = med + mad * threshold_factor
    num_windows = len(sig) // window_size
    seen_peak = False
    for pos in range(num_windows):
        start = pos * window_size
        end = start + window_size
        window = sig[start:end]
        if int(np.sum(window > threshold)) > min_elements or seen_peak:
            seen_peak = True
            if window[-1] > threshold:
                continue
            return min(end + min_trim, len(sig))
    return min_trim


def read_normalized_fast5(path: str, min_len: int = 8000) -> Optional[Tuple[str, np.ndarray]]:
    """Read a single-read FAST5 with h5py and apply exact Bonito trim + med_mad."""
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
    return str(read_id), norm


def _extract_chunks_worker(args: Tuple[str, int, int, int]) -> List[np.ndarray]:
    path, chunksize, max_chunks, seed = args
    res = read_normalized_fast5(path, min_len=8000)
    if res is None:
        return []
    _, sig = res
    n_avail = len(sig) - chunksize
    if n_avail < 0:
        return []
    step = chunksize - 498
    starts = list(range(0, n_avail + 1, step))
    if len(starts) > max_chunks:
        rng = np.random.default_rng(seed)
        starts = sorted(rng.choice(starts, size=max_chunks, replace=False).tolist())
    return [sig[s:s + chunksize].astype(np.float16) for s in starts]


class FastaIndex:
    """Fast random access to GRCh38 FASTA via .fai index."""

    def __init__(self, fasta_path: str):
        self.fasta_path = fasta_path
        self.index: Dict[str, Tuple[int, int, int, int]] = {}
        with open(fasta_path + ".fai", "r") as fh:
            for line in fh:
                parts = line.strip().split("\t")
                self.index[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        self._fh = open(fasta_path, "rb")

    def fetch(self, chrom: str, start: int, end: int) -> str:
        length, offset, line_bases, line_bytes = self.index[chrom]
        start = max(0, start)
        end = min(length, end)
        if end <= start:
            return ""
        start_line, start_col = divmod(start, line_bases)
        end_line, end_col = divmod(end - 1, line_bases)
        byte_start = offset + start_line * line_bytes + start_col
        byte_end = offset + end_line * line_bytes + end_col + 1
        self._fh.seek(byte_start)
        raw = self._fh.read(byte_end - byte_start).decode("ascii")
        return raw.replace("\n", "").replace("\r", "").upper()

    def close(self) -> None:
        self._fh.close()


def extract_split(
    split_name: str,
    fast5_paths: List[str],
    out_dir: Path,
    teacher: torch.nn.Module,
    minimap2: str,
    human_mmi: str,
    human_fasta: str,
    chunksize: int = 3996,
    max_chunks_per_read: int = 16,
    target_chunks: int = 40000,
    batch_size: int = 128,
    workers: int = 16,
    seed: int = 42,
) -> Dict[str, int]:
    t0 = time.time()
    print(f"[{split_name}] Reading {len(fast5_paths)} FAST5 files with {workers} workers...", flush=True)
    jobs = [(p, chunksize, max_chunks_per_read, seed + i) for i, p in enumerate(fast5_paths)]
    chunks_list: List[np.ndarray] = []
    reads_used = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chs in pool.map(_extract_chunks_worker, jobs, chunksize=32):
            if chs:
                reads_used += 1
                chunks_list.extend(chs)
                if len(chunks_list) >= int(target_chunks * 1.35):
                    break

    chunks_arr = np.stack(chunks_list, axis=0)  # [N, 3996] float16
    print(f"[{split_name}] Extracted {len(chunks_arr)} raw chunks from {reads_used} reads in {time.time()-t0:.1f}s", flush=True)

    # Run Bonito default teacher in FP16 on GPU and decode greedy sequences
    t1 = time.time()
    n = len(chunks_arr)
    probs_all = np.empty((n, chunksize // 3, 5), dtype=np.float16)
    fasta_tmp = out_dir / f"{split_name}_teacher_calls.fasta"
    with open(fasta_tmp, "w") as fa, torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(chunks_arr[s:e]).to(device="cuda", dtype=torch.float16)[:, None, None, :]
            with torch.cuda.amp.autocast():
                pr = teacher(xb)[:, 0]  # [B, 1332, 5]
            pr_f32 = pr.float().cpu().numpy()
            probs_all[s:e] = pr_f32.astype(np.float16)
            for j in range(e - s):
                seq, _ = viterbi_search(pr_f32[j], ALPHABET, False, 1.0, 0.0)
                if len(seq) >= 150:
                    fa.write(f">{s + j}\n{seq}\n")
    print(f"[{split_name}] Bonito default inference + decode done in {time.time()-t1:.1f}s", flush=True)

    # Align teacher calls to GRCh38 with minimap2 to extract true reference DNA targets
    t2 = time.time()
    paf_tmp = out_dir / f"{split_name}_teacher_calls.paf"
    cmd = [minimap2, "-t", str(min(workers, 24)), "-x", "map-ont", "-c", "--secondary=no", human_mmi, str(fasta_tmp)]
    with open(paf_tmp, "w") as paf_out:
        subprocess.run(cmd, stdout=paf_out, stderr=subprocess.DEVNULL, check=True)
    print(f"[{split_name}] minimap2 alignment done in {time.time()-t2:.1f}s", flush=True)

    fai = FastaIndex(human_fasta)
    best_hits: Dict[int, Tuple[int, str, int, int, str]] = {}
    with open(paf_tmp, "r") as paf:
        for line in paf:
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            qid = int(cols[0])
            qlen = int(cols[1])
            qstart, qend = int(cols[2]), int(cols[3])
            strand = cols[4]
            tname = cols[5]
            tstart, tend = int(cols[7]), int(cols[8])
            nmatch, blen, mapq = int(cols[9]), int(cols[10]), int(cols[11])
            if mapq < 20 or blen <= 0 or qlen <= 0:
                continue
            ident = nmatch / blen
            qcov = (qend - qstart) / qlen
            rlen = tend - tstart
            if ident < 0.80 or qcov < 0.90 or not (180 <= rlen <= 580):
                continue
            prev = best_hits.get(qid)
            if prev is None or nmatch > prev[0]:
                best_hits[qid] = (nmatch, tname, tstart, tend, strand)

    kept_ids: List[int] = []
    ref_seqs: List[List[int]] = []
    for qid in sorted(best_hits.keys()):
        _, tname, tstart, tend, strand = best_hits[qid]
        ref_seq = fai.fetch(tname, tstart, tend)
        if strand == "-":
            ref_seq = ref_seq.translate(RC_TABLE)[::-1]
        if any(ch not in BASE_TO_ID for ch in ref_seq):
            continue
        if not (180 <= len(ref_seq) <= 580):
            continue
        kept_ids.append(qid)
        ref_seqs.append([BASE_TO_ID[ch] for ch in ref_seq])
        if len(kept_ids) >= target_chunks:
            break
    fai.close()

    m = len(kept_ids)
    max_ref = 600
    refs_arr = np.zeros((m, max_ref), dtype=np.uint8)
    lens_arr = np.zeros((m,), dtype=np.int32)
    for i, enc in enumerate(ref_seqs):
        refs_arr[i, :len(enc)] = enc
        lens_arr[i] = len(enc)

    idx_arr = np.asarray(kept_ids, dtype=np.int64)
    np.save(out_dir / f"{split_name}_chunks.npy", chunks_arr[idx_arr])
    np.save(out_dir / f"{split_name}_teacher_probs.npy", probs_all[idx_arr])
    np.save(out_dir / f"{split_name}_refs.npy", refs_arr)
    np.save(out_dir / f"{split_name}_ref_lens.npy", lens_arr)

    # Clean up large temporary FASTA/PAF
    fasta_tmp.unlink(missing_ok=True)
    paf_tmp.unlink(missing_ok=True)

    print(f"[{split_name}] Saved {m} reference-labeled chunks (mean ref len {lens_arr.mean():.1f} bp) "
          f"in total {time.time()-t0:.1f}s", flush=True)
    return {"reads_used": reads_used, "raw_chunks": n, "labeled_chunks": m, "mean_ref_len": float(lens_arr.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human-root", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/ex/human/fast5/human")
    ap.add_argument("--human-mmi", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/human.mmi")
    ap.add_argument("--human-fasta", default="/home/gpu1-user1/projects/TargetCall-v2/test/data/dl/refs/human.fasta")
    ap.add_argument("--minimap2", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/minimap2-2.24/minimap2")
    ap.add_argument("--out-dir", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/mixer_data")
    ap.add_argument("--train-chunks", type=int, default=40000)
    ap.add_argument("--dev-chunks", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f41 = sorted(glob.glob(os.path.join(args.human_root, "41", "*sequencing_run*.fast5")))
    f44 = sorted(glob.glob(os.path.join(args.human_root, "44", "*sequencing_run*.fast5")))
    f47 = sorted(glob.glob(os.path.join(args.human_root, "47", "*sequencing_run*.fast5")))
    # Interleave folders 41 and 44 so both folders contribute evenly
    train_files = [p for pair in zip(f41, f44) for p in pair]
    dev_files = f47[:400]

    print("Loading Bonito default teacher (94.6% accuracy) on CUDA...", flush=True)
    teacher = load_model(str(REPO / "checkpoints" / "default"), device="cuda", half=True)
    teacher.eval()

    meta = {}
    meta["train"] = extract_split(
        "train", train_files, out_dir, teacher, args.minimap2, args.human_mmi, args.human_fasta,
        max_chunks_per_read=16, target_chunks=args.train_chunks, workers=args.workers, seed=42,
    )
    meta["dev"] = extract_split(
        "dev", dev_files, out_dir, teacher, args.minimap2, args.human_mmi, args.human_fasta,
        max_chunks_per_read=10, target_chunks=args.dev_chunks, workers=args.workers, seed=100,
    )
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print("Dataset preparation complete:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
