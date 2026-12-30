#!/usr/bin/env python3
"""Train 64x64 array-aligned multi-exit INT8 Mixers on real HG002 data.

Two-stage hardware-exact training pipeline:
  Stage 1 (Float Multi-Exit Pretraining):
    Frame-level KL distillation from Bonito default (94.6%) + GRCh38 reference CTC loss
    across all exit heads simultaneously (elastic depth).
  Stage 2 (Hardware-Exact QAT + Blank Calibration + Packed INT8 Export):
    Exact BN folding -> 512-chunk power-of-two activation calibration -> QAT with
    power-of-two per-tensor acts, power-of-two per-channel INT8 weights, INT16 bias,
    SPU 8-segment Softmax STE, greedy-confidence entropy regularization, EMA weights,
    and per-exit blank-bias calibration on held-out folder 47.
"""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import parasail
import torch
from torch import nn
from torch.nn import functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from aligned_early_exit_mixer import (  # noqa: E402
    MIXER_PRESETS,
    AlignedMultiExitMixerQAT,
    create_aligned_mixer,
    export_packed_int8,
    greedy_ctc_decode,
    spu_softmax_int8_ste,
)

ALPHABET = ["N", "A", "C", "G", "T"]


def seq_identity(ref: str, pred: str) -> float:
    if not ref or not pred:
        return 0.0
    aln = parasail.nw_trace_striped_32(pred, ref, 8, 4, parasail.dnafull)
    r = aln.traceback.ref
    q = aln.traceback.query
    matches = sum(a == b for a, b in zip(r, q))
    return 100.0 * matches / max(len(r), 1)


class CachedDataset:
    def __init__(self, data_dir: Path, split: str):
        self.chunks = np.load(data_dir / f"{split}_chunks.npy")
        self.t_probs = np.load(data_dir / f"{split}_teacher_probs.npy")
        self.refs = np.load(data_dir / f"{split}_refs.npy")
        self.lens = np.load(data_dir / f"{split}_ref_lens.npy")
        self.n = len(self.chunks)

    def sample(self, idx: np.ndarray, device: torch.device):
        x = torch.from_numpy(self.chunks[idx].astype(np.float32))[:, None, None, :].to(device, non_blocking=True)
        tp = torch.from_numpy(self.t_probs[idx].astype(np.float32)).to(device, non_blocking=True)
        r = torch.from_numpy(self.refs[idx].astype(np.int64)).to(device, non_blocking=True)
        l = torch.from_numpy(self.lens[idx].astype(np.int64)).to(device, non_blocking=True)
        max_l = int(l.max().item())
        return x, tp, r[:, :max_l], l


@torch.no_grad()
def eval_dev_identity(
    model: AlignedMultiExitMixerQAT,
    dev: CachedDataset,
    device: torch.device,
    n_eval: int = 200,
    qat: bool = False,
    use_spu: bool = False,
) -> Dict[int, float]:
    model.eval()
    prev_spu = model.use_spu_softmax
    model.use_spu_softmax = use_spu
    n = min(n_eval, dev.n)
    idx = np.arange(n)
    idents: Dict[int, List[float]] = {b: [] for b in model.config.exit_blocks}
    ref_strs = ["".join(ALPHABET[c] for c in dev.refs[i, :dev.lens[i]]) for i in range(n)]

    for s in range(0, n, 32):
        e = min(s + 32, n)
        xb, _, _, _ = dev.sample(idx[s:e], device)
        outs = model.forward_all_exits(xb, qat=qat)
        for b, item in outs.items():
            seqs = greedy_ctc_decode(item["probs"])
            for j, seq in enumerate(seqs):
                idents[b].append(seq_identity(ref_strs[s + j], seq))

    model.use_spu_softmax = prev_spu
    return {b: float(np.mean(vals)) for b, vals in idents.items()}


def calibrate_observers(
    model: AlignedMultiExitMixerQAT,
    train: CachedDataset,
    device: torch.device,
    n_samples: int = 512,
    batch_size: int = 64,
    seed: int = 0,
) -> None:
    """Calibrate power-of-two activation observers on folded float model."""
    model.eval()
    model.set_observing(True, reset=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(train.n, size=min(n_samples, train.n), replace=False)
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            xb, _, _, _ = train.sample(idx[s:s + batch_size], device)
            _ = model.forward_all_exits(xb, qat=False)
    model.set_observing(False)


@torch.no_grad()
def calibrate_blank_bias_on_dev(
    model: AlignedMultiExitMixerQAT,
    dev: CachedDataset,
    device: torch.device,
    n_eval: int = 256,
    candidates: Tuple[float, ...] = (-0.75, -0.50, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25),
) -> Dict[int, Tuple[float, float]]:
    """Select per-exit blank bias offset on dev folder 47 maximizing greedy identity."""
    model.eval()
    n = min(n_eval, dev.n)
    idx = np.arange(n)
    ref_strs = ["".join(ALPHABET[c] for c in dev.refs[i, :dev.lens[i]]) for i in range(n)]

    # Cache QAT logits per exit once
    cached_logits: Dict[int, List[torch.Tensor]] = {b: [] for b in model.config.exit_blocks}
    # Temporarily zero blank_bias_offset to get raw quantized logits + current offset
    base_offsets = {b: float(model.blank_bias_offset[str(b)].item()) for b in model.config.exit_blocks}
    for s in range(0, n, 32):
        e = min(s + 32, n)
        xb, _, _, _ = dev.sample(idx[s:e], device)
        outs = model.forward_all_exits(xb, qat=True)
        for b, item in outs.items():
            cached_logits[b].append(item["logits"].cpu())

    best_map: Dict[int, Tuple[float, float]] = {}
    for b in model.config.exit_blocks:
        logits_b = torch.cat(cached_logits[b], dim=0)  # [N, T, 5]
        best_delta = 0.0
        best_id = -1.0
        for delta in candidates:
            adj = logits_b.clone()
            adj[..., 0] += delta
            seqs = greedy_ctc_decode(adj)
            mean_id = float(np.mean([seq_identity(ref_strs[i], seqs[i]) for i in range(n)]))
            if mean_id > best_id:
                best_id = mean_id
                best_delta = delta
        new_val = base_offsets[b] + best_delta
        # Fold blank bias offset directly into exit head bias[0] so QAT and packed INT8 match bit-for-bit.
        model.exit_heads[str(b)].linear.bias.data[0] += new_val
        model.blank_bias_offset[str(b)].zero_()
        best_map[b] = (new_val, best_id)
    return best_map


def exit_weights(exit_blocks: Tuple[int, ...]) -> Dict[int, float]:
    """Emphasize final exit so early heads never bottleneck deep backbone capacity."""
    if len(exit_blocks) == 4:
        ws = [0.05, 0.15, 0.15, 0.65]
    elif len(exit_blocks) == 3:
        ws = [0.10, 0.20, 0.70]
    elif len(exit_blocks) == 2:
        ws = [0.15, 0.85]
    else:
        ws = [1.0 / len(exit_blocks)] * len(exit_blocks)
    return dict(zip(exit_blocks, ws))


def train_preset(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / args.preset
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CachedDataset(data_dir, "train")
    dev_ds = CachedDataset(data_dir, "dev")
    print(f"[{args.preset}] Loaded train={train_ds.n}, dev={dev_ds.n} on {device}", flush=True)

    model = create_aligned_mixer(args.preset, use_spu_softmax=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.preset}] Config={model.config} params={n_params:,}", flush=True)

    ew = exit_weights(model.config.exit_blocks)
    ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    rng = np.random.default_rng(args.seed)
    history: Dict[str, List[dict]] = {"stage1": [], "stage2_qat": []}

    # =========================================================================
    # STAGE 1: Float Multi-Exit Pretraining (Bonito 94.6% KL + GRCh38 CTC)
    # =========================================================================
    opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr1, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.steps1, eta_min=args.lr1 * 0.02)
    t0 = time.time()
    print(f"\n[{args.preset}] === STAGE 1: Float Multi-Exit Training ({args.steps1} steps, batch={args.batch1}) ===", flush=True)

    for step in range(1, args.steps1 + 1):
        model.train()
        idx = rng.integers(0, train_ds.n, size=args.batch1)
        xb, t_probs, refs, ref_lens = train_ds.sample(idx, device)

        opt1.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outs = model.forward_all_exits(xb, qat=False)
            loss_total = torch.zeros((), device=device, dtype=torch.float32)
            final_b = model.config.exit_blocks[-1]
            # Self-distillation teacher from the Mixer's OWN final exit (same Mixer CTC alignment!)
            self_teacher_p = F.softmax(outs[final_b]["logits"].detach().float() / 2.0, dim=-1)
            for b, item in outs.items():
                logits = item["logits"].float()
                log_p = F.log_softmax(logits, dim=-1)
                in_lens = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=device)
                ctc = ctc_fn(log_p.transpose(0, 1), refs, in_lens, ref_lens)
                smooth = -log_p.mean()
                loss_b = 0.985 * ctc + 0.015 * smooth
                if args.kl_weight1 > 0.0:
                    kl = -(t_probs * log_p).sum(dim=-1).mean()
                    loss_b = loss_b + args.kl_weight1 * kl
                if b != final_b and args.self_distill > 0.0 and step > int(args.steps1 * 0.2):
                    stud_log_p = F.log_softmax(logits / 2.0, dim=-1)
                    sd_kl = F.kl_div(stud_log_p, self_teacher_p, reduction="none").sum(dim=-1).mean() * 4.0
                    loss_b = loss_b + args.self_distill * sd_kl
                loss_total = loss_total + ew[b] * loss_b

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt1.step()
        sched1.step()

        if step % args.log_every == 0 or step == args.steps1:
            elapsed = time.time() - t0
            msg = f"  [S1 step {step:5d}/{args.steps1}] loss={loss_total.item():.4f} lr={sched1.get_last_lr()[0]:.2e} ({elapsed:.0f}s)"
            if step % args.eval_every == 0 or step == args.steps1:
                dev_ids = eval_dev_identity(model, dev_ds, device, n_eval=160, qat=False)
                id_str = " ".join(f"e{b}={v:.2f}%" for b, v in dev_ids.items())
                msg += f" | dev greedy id: {id_str}"
                history["stage1"].append({"step": step, "loss": float(loss_total.item()), "dev_id": dev_ids})
            print(msg, flush=True)

    torch.save({"config": model.config.__dict__, "state_dict": model.state_dict()}, out_dir / "float_model.pt")

    # =========================================================================
    # STAGE 2: Fold BN -> Power-of-Two Calibration -> Hardware-Exact QAT
    # =========================================================================
    print(f"\n[{args.preset}] === STAGE 2: BN Folding + Pow2 Calibration + Hardware-Exact QAT ({args.steps2} steps) ===", flush=True)
    model.eval()
    model.fold_bn_()
    calibrate_observers(model, train_ds, device, n_samples=512, batch_size=64, seed=args.seed)
    pre_qat_ids = eval_dev_identity(model, dev_ds, device, n_eval=200, qat=True)
    print("  [Static PTQ before QAT] dev greedy id:", " ".join(f"e{b}={v:.2f}%" for b, v in pre_qat_ids.items()), flush=True)

    # Enable SPU-Softmax STE during QAT
    model.use_spu_softmax = True
    opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr2, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.steps2, eta_min=args.lr2 * 0.05)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.995
    t1 = time.time()

    for step in range(1, args.steps2 + 1):
        model.train()
        # Re-calibrate activation scales lightly during first 20% of QAT, then freeze
        if step == int(args.steps2 * 0.2):
            calibrate_observers(model, train_ds, device, n_samples=512, batch_size=64, seed=args.seed + step)
            model.train()

        idx = rng.integers(0, train_ds.n, size=args.batch2)
        xb, t_probs, refs, ref_lens = train_ds.sample(idx, device)

        opt2.zero_grad(set_to_none=True)
        outs = model.forward_all_exits(xb, qat=True)
        loss_total = torch.zeros((), device=device, dtype=torch.float32)
        final_b = model.config.exit_blocks[-1]
        self_teacher_p = F.softmax(outs[final_b]["logits"].detach().float() / 2.0, dim=-1)
        for b, item in outs.items():
            logits = item["logits"].float()
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            in_lens = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=device)
            ctc = ctc_fn(log_p.transpose(0, 1), refs, in_lens, ref_lens)
            # Label smoothing 0.015 (same recipe as main:README.md) + self-distillation + greedy entropy
            smooth = -log_p.mean()
            entropy = -(probs * log_p).sum(dim=-1).mean()
            loss_b = 0.985 * ctc + 0.015 * smooth + args.entropy_weight * entropy
            if args.kl_weight2 > 0.0:
                kl = -(t_probs * log_p).sum(dim=-1).mean()
                loss_b = loss_b + args.kl_weight2 * kl
            if b != final_b and args.self_distill > 0.0:
                stud_log_p = F.log_softmax(logits / 2.0, dim=-1)
                sd_kl = F.kl_div(stud_log_p, self_teacher_p, reduction="none").sum(dim=-1).mean() * 4.0
                loss_b = loss_b + args.self_distill * sd_kl
            loss_total = loss_total + ew[b] * loss_b

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt2.step()
        sched2.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v)

        if step % args.log_every == 0 or step == args.steps2:
            elapsed = time.time() - t1
            msg = f"  [S2 QAT step {step:4d}/{args.steps2}] loss={loss_total.item():.4f} lr={sched2.get_last_lr()[0]:.2e} ({elapsed:.0f}s)"
            if step % args.eval_every == 0 or step == args.steps2:
                dev_ids = eval_dev_identity(model, dev_ds, device, n_eval=160, qat=True, use_spu=False)
                id_str = " ".join(f"e{b}={v:.2f}%" for b, v in dev_ids.items())
                msg += f" | QAT dev greedy id: {id_str}"
                history["stage2_qat"].append({"step": step, "loss": float(loss_total.item()), "dev_id": dev_ids})
            print(msg, flush=True)

    # Load EMA weights if they beat raw weights on dev
    raw_ids = eval_dev_identity(model, dev_ds, device, n_eval=240, qat=True)
    raw_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(ema_state)
    ema_ids = eval_dev_identity(model, dev_ds, device, n_eval=240, qat=True)
    final_b = model.config.exit_blocks[-1]
    if ema_ids[final_b] >= raw_ids[final_b]:
        print(f"  Selected EMA weights ({ema_ids[final_b]:.2f}% >= raw {raw_ids[final_b]:.2f}%)", flush=True)
    else:
        model.load_state_dict(raw_state)
        print(f"  Kept raw QAT weights ({raw_ids[final_b]:.2f}% > EMA {ema_ids[final_b]:.2f}%)", flush=True)

    # Final observer calibration & per-exit blank-bias calibration on held-out dev folder 47
    blank_cal = calibrate_blank_bias_on_dev(model, dev_ds, device, n_eval=256)
    print("  [Dev Blank-Bias Calibration]:",
          " ".join(f"e{b}: bias={v[0]:+.3f} -> {v[1]:.2f}%" for b, v in blank_cal.items()), flush=True)

    # Verify Float-Softmax vs RHB-Lite SPU 8-segment Softmax on dev set
    ids_float_sm = eval_dev_identity(model, dev_ds, device, n_eval=256, qat=True, use_spu=False)
    ids_spu_sm = eval_dev_identity(model, dev_ds, device, n_eval=256, qat=True, use_spu=True)
    print("  [Dev QAT Final — Float Softmax]:", " ".join(f"e{b}={v:.2f}%" for b, v in ids_float_sm.items()), flush=True)
    print("  [Dev QAT Final — SPU8  Softmax]:", " ".join(f"e{b}={v:.2f}%" for b, v in ids_spu_sm.items()), flush=True)

    # Save QAT checkpoint & export packed CPU INT8 checkpoint + verify bit-exact INT32 parity
    torch.save({"config": model.config.__dict__, "state_dict": model.state_dict()}, out_dir / "qat_model.pt")
    model_cpu = copy.deepcopy(model).cpu().eval()
    model_cpu.use_spu_softmax = False
    packed_int8 = export_packed_int8(model_cpu)
    torch.save({"config": model.config.__dict__, "state_dict": packed_int8.state_dict()}, out_dir / "packed_int8.pt")

    x_chk = torch.from_numpy(dev_ds.chunks[:2].astype(np.float32))[:, None, None, :]
    with torch.no_grad():
        q_out = model_cpu.forward_all_exits(x_chk, qat=True)[final_b]["probs"]
        p_out = packed_int8.forward_int32_reference(x_chk, exit_block=final_b)
        max_parity_err = float((q_out - p_out).abs().max().item())
    print(f"  [Packed INT8 Export] max parity diff vs QAT INT32 ref: {max_parity_err:.2e}", flush=True)
    assert max_parity_err < 1e-5, f"Parity error too high: {max_parity_err}"

    summary = {
        "preset": args.preset,
        "params": n_params,
        "pre_qat_ptq_dev_id": pre_qat_ids,
        "blank_calibration": {str(b): {"offset": v[0], "dev_id": v[1]} for b, v in blank_cal.items()},
        "final_dev_id_float_softmax": ids_float_sm,
        "final_dev_id_spu_softmax": ids_spu_sm,
        "packed_int8_parity_max_err": max_parity_err,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.preset}] Done! Saved checkpoints and summary to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", required=True, choices=sorted(MIXER_PRESETS))
    ap.add_argument("--data-dir", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/mixer_data")
    ap.add_argument("--out-dir", default="/home/gpu1-user1/home/.gemini/antigravity/brain/8a092f29-3ac0-4f00-a817-9d77c39274b1/scratch/mixer_runs")
    ap.add_argument("--steps1", type=int, default=8000)
    ap.add_argument("--batch1", type=int, default=64)
    ap.add_argument("--lr1", type=float, default=3.0e-3)
    ap.add_argument("--kl-weight1", type=float, default=0.0)
    ap.add_argument("--self-distill", type=float, default=0.25)
    ap.add_argument("--steps2", type=int, default=3000)
    ap.add_argument("--batch2", type=int, default=64)
    ap.add_argument("--lr2", type=float, default=4e-4)
    ap.add_argument("--kl-weight2", type=float, default=0.0)
    ap.add_argument("--entropy-weight", type=float, default=0.01)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_preset(args)


if __name__ == "__main__":
    main()
