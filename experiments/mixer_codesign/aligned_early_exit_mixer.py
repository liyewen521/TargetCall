"""64x64 array-aligned, multi-exit, hardware-exact INT8 MLP-Mixer prototype.

Implements:
  1. Hardware-native presets aligned to the 64x64 MAC array:
       - aligned_w64_c64_b16 (W=64, C=64, B=16; 2.59x fewer cycles, 97.2% util)
       - aligned_w64_c128_b8 (W=64, C=128, B=8; +33% params, 1.72x fewer cycles, 96.3% util)
       - aligned_w64_c64_b12 / b18, aligned_w64_c128_b12, baseline_w32_c96_b12
  2. Multi-exit CTC architecture (elastic depth) with learnable per-exit blank-bias
     calibration, filtering-aware multi-exit self-distillation loss, and 2D
     (progressive-prefix x elastic-depth) streaming inference with proactive IVFS hints.
  3. Hardware-exact QAT matching the RHB-Lite / IVFS Pure INT8 contract:
       - power-of-two per-tensor activation scales (zp=0 post-ReLU, zp=128 signed)
       - power-of-two per-channel symmetric INT8 weights ([-127, 127])
       - INT16 bias quantization rounded to s_in * s_w[ch]
       - 8-segment piecewise-linear SPU Softmax approximation with STE
  4. Exact BN folding, conversion to native packed PyTorch INT8 (nn.quantized.Linear),
     and RHB-Lite quantization-annotated ONNX export (Gemm/Add/Relu/Reshape/Softmax only).
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MixerConfig:
    name: str
    channels: int
    window: int
    blocks: int
    exit_blocks: Tuple[int, ...]
    stride: int = 3
    classes: int = 5
    chunksize: int = 3996
    overlap: int = 498
    batchsize: int = 32
    input_scale: float = 1.0 / 32.0
    bias_bits: int = 16


MIXER_PRESETS: Dict[str, MixerConfig] = {
    "baseline_w32_c96_b12": MixerConfig(
        name="baseline_w32_c96_b12",
        channels=96,
        window=32,
        blocks=12,
        exit_blocks=(6, 12),
    ),
    "aligned_w64_c64_b12": MixerConfig(
        name="aligned_w64_c64_b12",
        channels=64,
        window=64,
        blocks=12,
        exit_blocks=(4, 8, 12),
    ),
    "aligned_w64_c64_b16": MixerConfig(
        name="aligned_w64_c64_b16",
        channels=64,
        window=64,
        blocks=16,
        exit_blocks=(4, 8, 12, 16),
    ),
    "aligned_w64_c64_b18": MixerConfig(
        name="aligned_w64_c64_b18",
        channels=64,
        window=64,
        blocks=18,
        exit_blocks=(6, 12, 18),
    ),
    "aligned_w64_c128_b8": MixerConfig(
        name="aligned_w64_c128_b8",
        channels=128,
        window=64,
        blocks=8,
        exit_blocks=(4, 8),
    ),
    "aligned_w64_c128_b12": MixerConfig(
        name="aligned_w64_c128_b12",
        channels=128,
        window=64,
        blocks=12,
        exit_blocks=(4, 8, 12),
    ),
}


# ---------------------------------------------------------------------------
# Hardware-exact power-of-two quantization & SPU Softmax primitives (STE)
# ---------------------------------------------------------------------------

def ceil_pow2(x: torch.Tensor, min_exp: int = -16, max_exp: int = 8) -> torch.Tensor:
    """Round positive scalar/tensor up to the nearest power of two via exact frexp/ldexp."""
    clamped = x.clamp(min=2.0 ** min_exp)
    mantissa, exponent = torch.frexp(clamped)
    # x = mantissa * 2^exponent with mantissa in [0.5, 1.0).
    # Exact powers of two have mantissa == 0.5 -> 2^(exponent - 1); otherwise ceil is 2^exponent.
    exp = torch.where(mantissa == 0.5, exponent - 1, exponent).clamp(min=min_exp, max=max_exp)
    return torch.ldexp(torch.ones_like(clamped), exp)


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def fake_quant_act_pow2(
    x: torch.Tensor,
    scale: torch.Tensor,
    unsigned: bool = False,
) -> torch.Tensor:
    """Power-of-two per-tensor activation fake-quantization with STE.

    Matches PureMLPMixerINT8:
      - post-ReLU (unsigned=True): quint8 [0, 255], zp=0
      - signed (unsigned=False):   quint8 [-128, 127] shifted by zp=128
    """
    qmin, qmax = (0.0, 255.0) if unsigned else (-128.0, 127.0)
    q = torch.clamp(ste_round(x / scale), qmin, qmax)
    return q * scale


def fake_quant_weight_per_channel_pow2(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 weight quantization with power-of-two scales."""
    max_abs = weight.detach().abs().amax(dim=1)
    scales = ceil_pow2(max_abs / 127.0)
    q = torch.clamp(ste_round(weight / scales.unsqueeze(1)), -127.0, 127.0)
    return q * scales.unsqueeze(1), scales


def fake_quant_bias(
    bias: torch.Tensor,
    in_scale: torch.Tensor,
    weight_scales: torch.Tensor,
    bias_bits: int = 16,
) -> torch.Tensor:
    """Quantize bias to integer multiples of (in_scale * weight_scales) with INT16 saturation."""
    b_scale = in_scale * weight_scales
    limit = float((1 << (bias_bits - 1)) - 1)
    q = torch.clamp(ste_round(bias / b_scale), -limit, limit)
    return q * b_scale


def spu_softmax_int8_ste(
    logits: torch.Tensor,
    in_scale: float = 1.0 / 16.0,
    out_scale: float = 1.0 / 128.0,
    sm_shift2: int = 2,
    alignment: int = 16,
) -> torch.Tensor:
    """RHB-Lite SPU 8-segment piecewise-linear Softmax forward with exact float STE backward.

    Matches static_softmax() in experiments/cascade_train/make_mixer_vectors.py so QAT
    trains through the actual silicon SPU exponential & reciprocal approximation.
    """
    float_probs = F.softmax(logits, dim=-1)
    with torch.no_grad():
        sm_shift1 = int(round(math.log2(1.0 / in_scale)))
        sm_shift0 = int(round(math.log2(1.0 / out_scale)))
        orig_shape = logits.shape
        cols = orig_shape[-1]
        q_logits = torch.clamp(torch.round(logits / in_scale), -128.0, 127.0).to(torch.int64)
        flat = q_logits.reshape(-1, cols)
        pad_cols = (-cols) % alignment
        if pad_cols:
            padded = F.pad(flat, (0, pad_cols), value=-128)
        else:
            padded = flat
        delta = padded - padded.amax(dim=-1, keepdim=True)

        input_factor = 1 << sm_shift1
        device = logits.device
        breaks = torch.tensor([-88, -53, -38, -25, -22, -12, -5], device=device, dtype=torch.int64)
        breaks = torch.div(breaks * input_factor, 16, rounding_mode="floor")
        slope = torch.tensor([0, 1, 4, 9, 15, 23, 38, 55], device=device, dtype=torch.int64)
        intercept = torch.tensor([0, 5, 15, 27, 37, 47, 58, 64], device=device, dtype=torch.int64)

        seg = torch.searchsorted(breaks, delta.contiguous(), right=True)
        exp_q6 = slope[seg] * delta + intercept[seg] * input_factor
        exp_clamped = exp_q6.clamp(0, 511 * 64).to(torch.float64)
        exp_codes = torch.round(torch.ldexp(exp_clamped, torch.tensor(sm_shift2 - 6, device=device)))
        exp_codes = exp_codes.clamp(0, 255).to(torch.int64)

        denom = exp_codes.sum(dim=-1, keepdim=True).clamp(min=1)
        recip_q20 = torch.div(1 << 20, denom, rounding_mode="floor")
        prob_q12 = (exp_codes[:, :cols] * recip_q20) >> 8
        scaled = torch.ldexp(prob_q12.to(torch.float64), torch.tensor(sm_shift0 - 12, device=device))
        hw_codes = torch.round(scaled).clamp(0, 127)
        hw_probs = (hw_codes.to(logits.dtype) * out_scale).reshape(orig_shape)
    return float_probs + (hw_probs - float_probs).detach()


# ---------------------------------------------------------------------------
# Hardware-exact QAT Linear & WindowMixerBlock
# ---------------------------------------------------------------------------

class PowerOfTwoActObserver(nn.Module):
    """Tracks EMA percentile activation range and snaps scale to a power of two.

    Uses p99.8 (default) percentile clipping over a strided subsample to prevent
    single extreme outliers in multi-million-element batches from wasting 2-3 bits
    of INT8 dynamic range (matching QUANT_V2.md p99.5 calibration). Avoids CPU-GPU
    synchronization (.item()) during forward passes.
    """

    def __init__(
        self,
        unsigned: bool = False,
        init_scale: float = 1.0 / 16.0,
        momentum: float = 0.1,
        percentile: float = 0.999,
    ):
        super().__init__()
        self.unsigned = unsigned
        self.momentum = momentum
        self.percentile = percentile
        self.observing = False
        self._has_observed = False
        self.register_buffer("scale", torch.tensor(float(init_scale)))
        self.register_buffer("ema_max", torch.tensor(float(init_scale * (255.0 if unsigned else 127.0))))

    def observe(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            vals = x.detach().float().reshape(-1)
            if not self.unsigned:
                vals = vals.abs()
            if self.percentile >= 1.0 or vals.numel() <= 64:
                cur = vals.amax()
            else:
                # Strided subsample to <= 65,536 elements for fast O(1) GPU quantile
                step = max(1, vals.numel() // 65536)
                sub = vals[::step]
                cur = torch.quantile(sub, self.percentile)
            if not self._has_observed:
                self.ema_max.copy_(cur.clamp(min=1e-4))
                self._has_observed = True
            else:
                self.ema_max.mul_(1.0 - self.momentum).add_(cur * self.momentum)
            denom = 255.0 if self.unsigned else 127.0
            self.scale.copy_(ceil_pow2(self.ema_max / denom, min_exp=-10, max_exp=4))

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if self.observing:
            self.observe(x)
        if qat:
            return fake_quant_act_pow2(x, self.scale, unsigned=self.unsigned)
        return x


class FoldedBNLinearQAT(nn.Module):
    """Linear (+ optional BatchNorm1d + optional ReLU) with exact BN folding & pow2 QAT."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bn: bool = True,
        relu: bool = False,
        bias_bits: int = 16,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.bn = nn.BatchNorm1d(out_features) if use_bn else None
        self.relu = relu
        self.bias_bits = bias_bits
        self.out_obs = PowerOfTwoActObserver(unsigned=relu, init_scale=1.0 / 16.0)

    def effective_weight_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return BN-folded (weight, bias) differentiably during training or eval."""
        w = self.linear.weight
        b = self.linear.bias
        if self.bn is None:
            return w, b
        inv_std = torch.rsqrt(self.bn.running_var + self.bn.eps)
        scale = self.bn.weight * inv_std
        w_fold = w * scale.unsqueeze(1)
        b_fold = (b - self.bn.running_mean) * scale + self.bn.bias
        return w_fold, b_fold

    def fold_bn_(self) -> None:
        """Fold BatchNorm1d into Linear in-place and replace BN with None."""
        if self.bn is None:
            return
        with torch.no_grad():
            w_fold, b_fold = self.effective_weight_bias()
            self.linear.weight.copy_(w_fold)
            self.linear.bias.copy_(b_fold)
        self.bn = None

    def forward(self, x: torch.Tensor, in_scale: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if qat:
            w, b = self.effective_weight_bias()
            if self.bn is not None and self.training:
                # Update BN running statistics on float pre-activations before folding.
                with torch.no_grad():
                    pre = F.linear(x.detach(), self.linear.weight.detach(), self.linear.bias.detach())
                    self.bn(pre.reshape(-1, pre.shape[-1]))
            w_q, w_scales = fake_quant_weight_per_channel_pow2(w)
            b_q = fake_quant_bias(b, in_scale, w_scales, bias_bits=self.bias_bits)
            y = F.linear(x, w_q, b_q)
        else:
            y = self.linear(x)
            if self.bn is not None:
                orig = y.shape
                y = self.bn(y.reshape(-1, orig[-1])).reshape(orig)
        if self.relu:
            y = F.relu(y)
        return self.out_obs(y, qat=qat)


class AlignedWindowMixerBlockQAT(nn.Module):
    """64x64-aligned shifted-window MLP-Mixer block (float + hardware-exact QAT)."""

    def __init__(self, channels: int, window: int, shift: int, bias_bits: int = 16):
        super().__init__()
        self.channels = channels
        self.window = window
        self.shift = shift
        self.tok_fc1 = FoldedBNLinearQAT(window, window, use_bn=True, relu=True, bias_bits=bias_bits)
        self.tok_fc2 = FoldedBNLinearQAT(window, window, use_bn=False, relu=False, bias_bits=bias_bits)
        self.token_sum_obs = PowerOfTwoActObserver(unsigned=False, init_scale=1.0 / 16.0)

        self.ch_fc1 = FoldedBNLinearQAT(channels, channels, use_bn=True, relu=True, bias_bits=bias_bits)
        self.ch_fc2 = FoldedBNLinearQAT(channels, channels, use_bn=False, relu=False, bias_bits=bias_bits)
        self.channel_sum_obs = PowerOfTwoActObserver(unsigned=False, init_scale=1.0 / 16.0)

    def fold_bn_(self) -> None:
        self.tok_fc1.fold_bn_()
        self.tok_fc2.fold_bn_()
        self.ch_fc1.fold_bn_()
        self.ch_fc2.fold_bn_()

    def forward(self, x: torch.Tensor, in_scale: torch.Tensor, qat: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, frames, channels = x.shape
        right = (-frames - self.shift) % self.window
        padded = F.pad(x, (0, 0, self.shift, right))
        windows = padded.reshape(batch, -1, self.window, channels).transpose(2, 3)

        h = self.tok_fc1(windows, in_scale, qat=qat)
        mixed = self.tok_fc2(h, self.tok_fc1.out_obs.scale, qat=qat)
        mixed = mixed.transpose(2, 3).reshape(batch, -1, channels)[:, self.shift:self.shift + frames]
        x = self.token_sum_obs(x + mixed, qat=qat)

        h2 = self.ch_fc1(x, self.token_sum_obs.scale, qat=qat)
        ch_out = self.ch_fc2(h2, self.ch_fc1.out_obs.scale, qat=qat)
        x = self.channel_sum_obs(x + ch_out, qat=qat)
        return x, self.channel_sum_obs.scale


class AlignedMultiExitMixerQAT(nn.Module):
    """Trainable float/QAT 64x64-aligned Pure INT8 Mixer with elastic-depth early exits."""

    def __init__(
        self,
        config: MixerConfig,
        share_exit_head: bool = False,
        use_spu_softmax: bool = False,
    ):
        super().__init__()
        if not config.exit_blocks or config.exit_blocks[-1] != config.blocks:
            raise ValueError("exit_blocks must be non-empty and end at config.blocks")
        self.config = config
        self.alphabet = ["N", "A", "C", "G", "T"]
        self.stride = config.stride
        self.features = config.channels
        self.qbias = 0.0
        self.qscale = 1.0
        self.share_exit_head = share_exit_head
        self.use_spu_softmax = use_spu_softmax
        self.register_buffer("input_scale", torch.tensor(float(config.input_scale)))

        self.patch = FoldedBNLinearQAT(
            config.stride, config.channels, use_bn=True, relu=True, bias_bits=config.bias_bits
        )
        self.encoder = nn.ModuleList([
            AlignedWindowMixerBlockQAT(
                channels=config.channels,
                window=config.window,
                shift=(config.window // 2) if (i % 2) else 0,
                bias_bits=config.bias_bits,
            )
            for i in range(config.blocks)
        ])

        if share_exit_head:
            shared = FoldedBNLinearQAT(
                config.channels, config.classes, use_bn=False, relu=False, bias_bits=config.bias_bits
            )
            self.exit_heads = nn.ModuleDict({str(b): shared for b in config.exit_blocks})
        else:
            self.exit_heads = nn.ModuleDict({
                str(b): FoldedBNLinearQAT(
                    config.channels, config.classes, use_bn=False, relu=False, bias_bits=config.bias_bits
                )
                for b in config.exit_blocks
            })
        # Learnable per-exit CTC blank-token (index 0) bias calibration.
        self.blank_bias_offset = nn.ParameterDict({
            str(b): nn.Parameter(torch.zeros(())) for b in config.exit_blocks
        })
        self._init_residual_projections()

    def _init_residual_projections(self) -> None:
        """Scale residual output projections by 1/sqrt(2*blocks) for deep stability."""
        resid_scale = 1.0 / math.sqrt(2.0 * max(self.config.blocks, 1))
        with torch.no_grad():
            for blk in self.encoder:
                blk.tok_fc2.linear.weight.mul_(resid_scale)
                blk.tok_fc2.linear.bias.zero_()
                blk.ch_fc2.linear.weight.mul_(resid_scale)
                blk.ch_fc2.linear.bias.zero_()

    def set_observing(self, enabled: bool = True, reset: bool = False) -> "AlignedMultiExitMixerQAT":
        """Enable or freeze all PowerOfTwoActObserver modules (zero GPU-CPU sync)."""
        for mod in self.modules():
            if isinstance(mod, PowerOfTwoActObserver):
                mod.observing = enabled
                if reset:
                    mod._has_observed = False
        return self

    def fold_bn_(self) -> "AlignedMultiExitMixerQAT":
        self.patch.fold_bn_()
        for block in self.encoder:
            block.fold_bn_()
        return self

    def _head_logits_and_probs(
        self,
        h: torch.Tensor,
        h_scale: torch.Tensor,
        exit_block: int,
        qat: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = str(exit_block)
        logits = self.exit_heads[key](h, h_scale, qat=qat)
        # Apply learnable CTC blank bias offset (index 0 = blank 'N')
        offset = self.blank_bias_offset[key]
        if offset.requires_grad or float(offset.item()) != 0.0:
            delta = torch.zeros(self.config.classes, device=logits.device, dtype=logits.dtype)
            delta[0] = offset
            logits = logits + delta
        if qat and self.use_spu_softmax:
            probs = spu_softmax_int8_ste(
                logits,
                in_scale=float(self.exit_heads[key].out_obs.scale.item()),
                out_scale=1.0 / 128.0,
            )
        else:
            probs = F.softmax(logits, dim=-1)
        return logits, probs

    def forward_all_exits(
        self,
        x: torch.Tensor,
        qat: bool = False,
        max_block: Optional[int] = None,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """Run up to ``max_block`` and return logits & NDWC probabilities at each exit."""
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Expected input shape [batch, 1, 1, samples]")
        if qat:
            x = fake_quant_act_pow2(x, self.input_scale, unsigned=False)
        pad_r = (-x.size(-1)) % self.stride
        patches = F.pad(x, (0, pad_r)).reshape(x.size(0), -1, self.stride)
        h = self.patch(patches, self.input_scale, qat=qat)
        cur_scale = self.patch.out_obs.scale

        stop_at = max_block or self.config.blocks
        exits = set(self.config.exit_blocks)
        outputs: Dict[int, Dict[str, torch.Tensor]] = {}
        for idx, block in enumerate(self.encoder, start=1):
            h, cur_scale = block(h, cur_scale, qat=qat)
            if idx in exits:
                logits, probs = self._head_logits_and_probs(h, cur_scale, idx, qat=qat)
                outputs[idx] = {
                    "logits": logits,
                    "probs": probs.unsqueeze(1),  # [batch, 1, time, 5] NDWC
                }
            if idx >= stop_at:
                break
        return outputs

    def forward(
        self,
        x: torch.Tensor,
        exit_block: Optional[int] = None,
        qat: bool = False,
    ) -> torch.Tensor:
        """Standard TargetCall NDWC forward returning [batch, 1, time, 5] probabilities."""
        target = exit_block or self.config.blocks
        outs = self.forward_all_exits(x, qat=qat, max_block=target)
        return outs[target]["probs"]

    @torch.no_grad()
    def forward_int32_reference(self, x: torch.Tensor, exit_block: Optional[int] = None) -> torch.Tensor:
        """Exact INT32-accumulation hardware reference using the packed INT8 weights.

        Avoids AVX2 non-VNNI 16-bit vpmaddubsw saturation on dev CPUs and mirrors
        RHB-Lite / AVX-512 VNNI exact INT32 MAC + power-of-two requantization.
        """
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Expected input shape [batch, 1, 1, samples]")
        target = exit_block or self.config.blocks
        if str(target) not in self.exit_heads:
            raise ValueError(f"exit_block {target} not in {self.config.exit_blocks}")

        def q_linear(x_val: torch.Tensor, q_lin: nn.quantized.Linear) -> torch.Tensor:
            wq, bq = q_lin._weight_bias()
            y = F.linear(x_val, wq.dequantize(), bq)
            if q_lin.zero_point == 0:
                y = F.relu(y)
                q = torch.clamp(torch.round(y / q_lin.scale), 0.0, 255.0)
            else:
                q = torch.clamp(torch.round(y / q_lin.scale), -128.0, 127.0)
            return q * q_lin.scale

        def q_add(a: torch.Tensor, b: torch.Tensor, qf: nn.quantized.QFunctional) -> torch.Tensor:
            q = torch.clamp(torch.round((a + b) / qf.scale), -128.0, 127.0)
            return q * qf.scale

        in_s = float(self.input_scale.item())
        x_q = torch.clamp(torch.round(x / in_s), -128.0, 127.0) * in_s
        patches = F.pad(x_q, (0, -x_q.size(-1) % self.stride)).reshape(x_q.size(0), -1, self.stride)
        h = q_linear(patches, self.patch[0])

        for idx, blk in enumerate(self.encoder, start=1):
            batch, frames, channels = h.shape
            right = (-frames - blk.shift) % blk.window
            padded = F.pad(h, (0, 0, blk.shift, right))
            windows = padded.reshape(batch, -1, blk.window, channels).transpose(2, 3)
            t1 = q_linear(windows, blk.token_mlp[0])
            t2 = q_linear(t1, blk.token_mlp[3])
            mixed = t2.transpose(2, 3).reshape(batch, -1, channels)[:, blk.shift:blk.shift + frames]
            h = q_add(h, mixed, blk.token_sum)
            c1 = q_linear(h, blk.channel_mlp[0])
            c2 = q_linear(c1, blk.channel_mlp[3])
            h = q_add(h, c2, blk.channel_sum)
            if idx == target:
                break

        logits = q_linear(h, self.exit_heads[str(target)])
        return F.softmax(logits, dim=-1).unsqueeze(1)

    @torch.no_grad()
    def forward_adaptive(
        self,
        x: torch.Tensor,
        confidence_threshold: float = 0.85,
        qat: bool = False,
    ) -> Dict[str, object]:
        """Elastic-depth early-exit inference with proactive IVFS load hint.

        Easy chunks exit as soon as mean frame peak probability >= confidence_threshold;
        ambiguous chunks continue to deeper blocks.
        """
        batch = x.size(0)
        device = x.device
        if qat:
            x_q = fake_quant_act_pow2(x, self.input_scale, unsigned=False)
        else:
            x_q = x
        pad_r = (-x_q.size(-1)) % self.stride
        patches = F.pad(x_q, (0, pad_r)).reshape(batch, -1, self.stride)
        frames = patches.size(1)

        h = self.patch(patches, self.input_scale, qat=qat)
        cur_scale = self.patch.out_obs.scale

        final_probs = torch.empty((batch, 1, frames, self.config.classes), device=device, dtype=h.dtype)
        exit_layer = torch.full((batch,), self.config.blocks, device=device, dtype=torch.int64)
        confidences = torch.zeros((batch,), device=device, dtype=h.dtype)
        active = torch.arange(batch, device=device)

        exits = set(self.config.exit_blocks)
        for idx, block in enumerate(self.encoder, start=1):
            if active.numel() == 0:
                break
            h, cur_scale = block(h, cur_scale, qat=qat)
            if idx in exits:
                _, probs = self._head_logits_and_probs(h, cur_scale, idx, qat=qat)
                conf = probs.amax(dim=-1).mean(dim=-1)  # [active_batch]
                is_last = idx == self.config.blocks
                done_mask = torch.ones_like(conf, dtype=torch.bool) if is_last else (conf >= confidence_threshold)
                if done_mask.any():
                    done_idx = active[done_mask]
                    final_probs[done_idx] = probs[done_mask].unsqueeze(1)
                    exit_layer[done_idx] = idx
                    confidences[done_idx] = conf[done_mask]
                keep_mask = ~done_mask
                active = active[keep_mask]
                h = h[keep_mask]

        deep_frac = float((exit_layer > self.config.exit_blocks[0]).float().mean().item())
        avg_blocks = float(exit_layer.float().mean().item())
        return {
            "probs": final_probs,
            "exit_layer": exit_layer,
            "confidence": confidences,
            "avg_blocks": avg_blocks,
            "compute_fraction": avg_blocks / self.config.blocks,
            # Proactive IVFS hint: fraction of chunks requiring deep verification
            "proactive_deep_fraction": deep_frac,
        }


# ---------------------------------------------------------------------------
# Filtering-aware multi-exit self-distillation loss & Greedy CTC helper
# ---------------------------------------------------------------------------

class MultiExitFilteringLoss(nn.Module):
    """Joint multi-exit CTC + final-to-early logit distillation + greedy-confidence loss."""

    def __init__(
        self,
        exit_blocks: Sequence[int],
        distill_weight: float = 0.5,
        confidence_weight: float = 0.05,
        temperature: float = 2.0,
    ):
        super().__init__()
        self.exit_blocks = tuple(exit_blocks)
        self.distill_weight = distill_weight
        self.confidence_weight = confidence_weight
        self.temperature = temperature
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def forward(
        self,
        exit_outputs: Dict[int, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        final_b = self.exit_blocks[-1]
        teacher_logits = exit_outputs[final_b]["logits"].detach()
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)

        total = torch.zeros((), device=teacher_logits.device, dtype=teacher_logits.dtype)
        metrics: Dict[str, float] = {}
        n_exits = len(self.exit_blocks)

        for rank, b in enumerate(self.exit_blocks, start=1):
            logits = exit_outputs[b]["logits"]  # [B, T, C]
            log_probs = F.log_softmax(logits, dim=-1)
            batch, frames, _ = log_probs.shape
            in_lens = torch.full((batch,), frames, dtype=torch.long, device=logits.device)
            ctc_loss = self.ctc(log_probs.transpose(0, 1), targets, in_lens, target_lengths)
            weight = rank / sum(range(1, n_exits + 1))
            loss_b = ctc_loss

            if b != final_b and self.distill_weight > 0.0:
                stud_log_p = F.log_softmax(logits / self.temperature, dim=-1)
                kl = F.kl_div(stud_log_p, teacher_probs, reduction="none").sum(dim=-1).mean() * (self.temperature ** 2)
                loss_b = loss_b + self.distill_weight * kl

            if self.confidence_weight > 0.0:
                # Encourage sharp peaky distributions friendly to beam=1 greedy CTC decoding.
                probs = log_probs.exp()
                entropy = -(probs * log_probs).sum(dim=-1).mean()
                loss_b = loss_b + self.confidence_weight * entropy

            total = total + weight * loss_b
            metrics[f"exit_{b}_ctc"] = float(ctc_loss.detach().item())

        metrics["total_loss"] = float(total.detach().item())
        return total, metrics


def greedy_ctc_decode(
    probs: torch.Tensor,
    alphabet: Sequence[str] = ("N", "A", "C", "G", "T"),
) -> List[str]:
    """Zero-beam greedy CTC collapse (argmax -> dedup consecutive -> drop blank 0)."""
    if probs.ndim == 4:
        probs = probs.squeeze(1)
    indices = probs.argmax(dim=-1).cpu().tolist()
    decoded: List[str] = []
    for row in indices:
        chars: List[str] = []
        prev = -1
        for idx in row:
            if idx != prev and idx != 0:
                chars.append(alphabet[idx])
            prev = idx
        decoded.append("".join(chars))
    return decoded


# ---------------------------------------------------------------------------
# Packed native PyTorch INT8 model (compatible with pure_mixer.py conventions)
# ---------------------------------------------------------------------------

class AlignedWindowMixerBlockINT8(nn.Module):
    """Native CPU INT8 shifted-window Mixer block using nn.quantized.Linear."""

    def __init__(self, channels: int, window: int, shift: int):
        super().__init__()
        self.channels = channels
        self.window = window
        self.shift = shift
        self.token_mlp = self._mlp(window)
        self.channel_mlp = self._mlp(channels)
        self.token_sum = nn.quantized.QFunctional()
        self.channel_sum = nn.quantized.QFunctional()

    @staticmethod
    def _mlp(width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.quantized.Linear(width, width),
            nn.Identity(),
            nn.ReLU(),
            nn.quantized.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, channels = x.shape
        right = (-frames - self.shift) % self.window
        padded = F.pad(x, (0, 0, self.shift, right))
        windows = padded.reshape(batch, -1, self.window, channels)
        mixed = self.token_mlp(windows.transpose(2, 3)).transpose(2, 3)
        mixed = mixed.reshape(batch, -1, channels)[:, self.shift:self.shift + frames]
        x = self.token_sum.add(x, mixed)
        return self.channel_sum.add(x, self.channel_mlp(x))


class AlignedMultiExitMixerINT8(nn.Module):
    """Packed CPU INT8 64x64-aligned Multi-Exit Mixer with adaptive early exit."""

    def __init__(self, config: MixerConfig):
        super().__init__()
        self.config = config
        self.alphabet = ["N", "A", "C", "G", "T"]
        self.stride = config.stride
        self.features = config.channels
        self.qbias = 0.0
        self.qscale = 1.0
        self.register_buffer("input_scale", torch.tensor(float(config.input_scale)))
        self.patch = nn.Sequential(
            nn.quantized.Linear(config.stride, config.channels),
            nn.Identity(),
            nn.ReLU(),
        )
        self.encoder = nn.ModuleList([
            AlignedWindowMixerBlockINT8(
                channels=config.channels,
                window=config.window,
                shift=(config.window // 2) if (i % 2) else 0,
            )
            for i in range(config.blocks)
        ])
        self.exit_heads = nn.ModuleDict({
            str(b): nn.quantized.Linear(config.channels, config.classes)
            for b in config.exit_blocks
        })

    def forward(self, x: torch.Tensor, exit_block: Optional[int] = None) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Expected input shape [batch, 1, 1, samples]")
        target = exit_block or self.config.blocks
        if str(target) not in self.exit_heads:
            raise ValueError(f"exit_block {target} not in {self.config.exit_blocks}")
        xq = torch.quantize_per_tensor(x, float(self.input_scale), 128, torch.quint8)
        patches = F.pad(xq, (0, -xq.size(-1) % self.stride)).reshape(xq.size(0), -1, self.stride)
        h = self.patch(patches)
        for idx, block in enumerate(self.encoder, start=1):
            h = block(h)
            if idx == target:
                break
        logits = self.exit_heads[str(target)](h).dequantize()
        return F.softmax(logits, dim=-1).unsqueeze(1)

    @torch.no_grad()
    def forward_int32_reference(self, x: torch.Tensor, exit_block: Optional[int] = None) -> torch.Tensor:
        """Exact INT32-accumulation hardware reference using the packed INT8 weights.

        Avoids AVX2 non-VNNI 16-bit vpmaddubsw saturation on dev CPUs and mirrors
        RHB-Lite / AVX-512 VNNI exact INT32 MAC + power-of-two requantization.
        """
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Expected input shape [batch, 1, 1, samples]")
        target = exit_block or self.config.blocks
        if str(target) not in self.exit_heads:
            raise ValueError(f"exit_block {target} not in {self.config.exit_blocks}")

        def q_linear(x_val: torch.Tensor, q_lin: nn.quantized.Linear) -> torch.Tensor:
            wq, bq = q_lin._weight_bias()
            y = F.linear(x_val, wq.dequantize(), bq)
            if q_lin.zero_point == 0:
                y = F.relu(y)
                q = torch.clamp(torch.round(y / q_lin.scale), 0.0, 255.0)
            else:
                q = torch.clamp(torch.round(y / q_lin.scale), -128.0, 127.0)
            return q * q_lin.scale

        def q_add(a: torch.Tensor, b: torch.Tensor, qf: nn.quantized.QFunctional) -> torch.Tensor:
            q = torch.clamp(torch.round((a + b) / qf.scale), -128.0, 127.0)
            return q * qf.scale

        in_s = float(self.input_scale.item())
        x_q = torch.clamp(torch.round(x / in_s), -128.0, 127.0) * in_s
        patches = F.pad(x_q, (0, -x_q.size(-1) % self.stride)).reshape(x_q.size(0), -1, self.stride)
        h = q_linear(patches, self.patch[0])

        for idx, blk in enumerate(self.encoder, start=1):
            batch, frames, channels = h.shape
            right = (-frames - blk.shift) % blk.window
            padded = F.pad(h, (0, 0, blk.shift, right))
            windows = padded.reshape(batch, -1, blk.window, channels).transpose(2, 3)
            t1 = q_linear(windows, blk.token_mlp[0])
            t2 = q_linear(t1, blk.token_mlp[3])
            mixed = t2.transpose(2, 3).reshape(batch, -1, channels)[:, blk.shift:blk.shift + frames]
            h = q_add(h, mixed, blk.token_sum)
            c1 = q_linear(h, blk.channel_mlp[0])
            c2 = q_linear(c1, blk.channel_mlp[3])
            h = q_add(h, c2, blk.channel_sum)
            if idx == target:
                break

        logits = q_linear(h, self.exit_heads[str(target)])
        return F.softmax(logits, dim=-1).unsqueeze(1)

    @torch.no_grad()
    def forward_adaptive(
        self,
        x: torch.Tensor,
        confidence_threshold: float = 0.85,
    ) -> Dict[str, object]:
        """Native INT8 elastic-depth early exit returning probabilities + IVFS load hint."""
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Expected input shape [batch, 1, 1, samples]")
        batch = x.size(0)
        xq = torch.quantize_per_tensor(x, float(self.input_scale), 128, torch.quint8)
        patches = F.pad(xq, (0, -xq.size(-1) % self.stride)).reshape(batch, -1, self.stride)
        frames = patches.size(1)
        h = self.patch(patches)

        final_probs = torch.empty((batch, 1, frames, self.config.classes), dtype=torch.float32)
        exit_layer = torch.full((batch,), self.config.blocks, dtype=torch.int64)
        confidences = torch.zeros((batch,), dtype=torch.float32)
        active = torch.arange(batch)

        exits = set(self.config.exit_blocks)
        for idx, block in enumerate(self.encoder, start=1):
            if active.numel() == 0:
                break
            h = block(h)
            if idx in exits:
                logits = self.exit_heads[str(idx)](h).dequantize()
                probs = F.softmax(logits, dim=-1)
                conf = probs.amax(dim=-1).mean(dim=-1)
                is_last = idx == self.config.blocks
                done_mask = torch.ones_like(conf, dtype=torch.bool) if is_last else (conf >= confidence_threshold)
                if done_mask.any():
                    done_idx = active[done_mask]
                    final_probs[done_idx] = probs[done_mask].unsqueeze(1)
                    exit_layer[done_idx] = idx
                    confidences[done_idx] = conf[done_mask]
                keep_mask = ~done_mask
                active = active[keep_mask]
                h = h[keep_mask]

        avg_blocks = float(exit_layer.float().mean().item())
        return {
            "probs": final_probs,
            "exit_layer": exit_layer,
            "confidence": confidences,
            "avg_blocks": avg_blocks,
            "compute_fraction": avg_blocks / self.config.blocks,
            "proactive_deep_fraction": float((exit_layer > self.config.exit_blocks[0]).float().mean().item()),
        }


def _pack_linear_from_qat(
    src: FoldedBNLinearQAT,
    dst: nn.quantized.Linear,
    in_scale: float,
    extra_bias: Optional[torch.Tensor] = None,
) -> float:
    """Pack a FoldedBNLinearQAT layer into an nn.quantized.Linear with pow2 scales."""
    with torch.no_grad():
        w, b = src.effective_weight_bias()
        w = w.detach().cpu().float()
        b = b.detach().cpu().float().clone()
        if extra_bias is not None:
            b = b + extra_bias.detach().cpu().float()

        w_scales = ceil_pow2(w.abs().amax(dim=1) / 127.0)
        zps = torch.zeros(w.size(0), dtype=torch.int64)
        wq = torch.quantize_per_channel(w, w_scales, zps, axis=0, dtype=torch.qint8)

        b_scale = in_scale * w_scales
        limit = float((1 << (src.bias_bits - 1)) - 1)
        bq = torch.clamp(torch.round(b / b_scale), -limit, limit) * b_scale

        dst.set_weight_bias(wq, bq)
        out_scale = float(src.out_obs.scale.item())
        dst.scale = out_scale
        dst.zero_point = 0 if src.relu else 128
        return out_scale


def export_packed_int8(qat_model: AlignedMultiExitMixerQAT) -> AlignedMultiExitMixerINT8:
    """Convert a trained/calibrated AlignedMultiExitMixerQAT into packed CPU INT8."""
    qat_model.eval()
    cfg = qat_model.config
    int8_model = AlignedMultiExitMixerINT8(cfg)
    in_scale = float(qat_model.input_scale.item())
    int8_model.input_scale.fill_(in_scale)

    cur_scale = _pack_linear_from_qat(qat_model.patch, int8_model.patch[0], in_scale)
    exit_set = set(cfg.exit_blocks)
    exit_input_scales: Dict[int, float] = {}

    for idx, (src_blk, dst_blk) in enumerate(zip(qat_model.encoder, int8_model.encoder), start=1):
        s_t1 = _pack_linear_from_qat(src_blk.tok_fc1, dst_blk.token_mlp[0], cur_scale)
        _pack_linear_from_qat(src_blk.tok_fc2, dst_blk.token_mlp[3], s_t1)
        dst_blk.token_sum.scale = float(src_blk.token_sum_obs.scale.item())
        dst_blk.token_sum.zero_point = 128

        s_c1 = _pack_linear_from_qat(src_blk.ch_fc1, dst_blk.channel_mlp[0], dst_blk.token_sum.scale)
        _pack_linear_from_qat(src_blk.ch_fc2, dst_blk.channel_mlp[3], s_c1)
        dst_blk.channel_sum.scale = float(src_blk.channel_sum_obs.scale.item())
        dst_blk.channel_sum.zero_point = 128
        cur_scale = dst_blk.channel_sum.scale
        if idx in exit_set:
            exit_input_scales[idx] = cur_scale

    for b in cfg.exit_blocks:
        key = str(b)
        extra = torch.zeros(cfg.classes)
        extra[0] = float(qat_model.blank_bias_offset[key].item())
        _pack_linear_from_qat(
            qat_model.exit_heads[key],
            int8_model.exit_heads[key],
            exit_input_scales[b],
            extra_bias=extra,
        )
    int8_model.eval()
    return int8_model


# ---------------------------------------------------------------------------
# 2D (Progressive-Prefix x Elastic-Depth) Streaming Screener
# ---------------------------------------------------------------------------

class Progressive2DScreener:
    """Combines time-axis prefix budget (e.g., 1s..6s) with depth-axis early exit."""

    def __init__(
        self,
        model: nn.Module,
        matcher_fn,
        max_prefix_chunks: int = 7,
        confidence_threshold: float = 0.85,
    ):
        self.model = model
        self.matcher_fn = matcher_fn
        self.max_prefix_chunks = max_prefix_chunks
        self.confidence_threshold = confidence_threshold

    @torch.no_grad()
    def screen_read(self, chunks: torch.Tensor) -> Dict[str, object]:
        """Screen a single read's chunks [N, 1, 1, samples] progressively.

        Args:
            chunks: Ordered chunks of one read.
            matcher_fn: Callable(sequence: str) -> bool returning True on target match.
        """
        budget = min(chunks.size(0), self.max_prefix_chunks)
        accumulated_seq: List[str] = []
        blocks_executed = 0
        matched = False
        chunks_used = 0

        for idx in range(budget):
            chunk = chunks[idx:idx + 1]
            res = self.model.forward_adaptive(chunk, confidence_threshold=self.confidence_threshold)
            seq = greedy_ctc_decode(res["probs"])[0]
            accumulated_seq.append(seq)
            blocks_executed += int(res["exit_layer"].item())
            chunks_used += 1
            if self.matcher_fn("".join(accumulated_seq)):
                matched = True
                break

        full_blocks = chunks.size(0) * self.model.config.blocks
        return {
            "admitted": matched,
            "chunks_used": chunks_used,
            "total_chunks": int(chunks.size(0)),
            "blocks_executed": blocks_executed,
            "compute_fraction_vs_full_read": blocks_executed / max(full_blocks, 1),
            "sequence": "".join(accumulated_seq),
        }


# ---------------------------------------------------------------------------
# RHB-Lite Quantization-Annotated ONNX Export (Gemm/Add/Relu/Reshape/Softmax)
# ---------------------------------------------------------------------------

def export_rhblite_onnx(
    int8_model: AlignedMultiExitMixerINT8,
    out_path: Path,
    exit_block: Optional[int] = None,
    frames: int = 1332,
) -> Path:
    """Export a static batch=1 RHB-Lite multiplier-scale ONNX graph for a chosen exit.

    Uses strictly operators listed in operator_specification.md
    ({Gemm, Add, Relu, Reshape, Transpose, Pad, Slice, Softmax}) with exact
    shifted-window equivalence and RHB-Lite power-of-two multiplier scale attributes.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    cfg = int8_model.config
    target = exit_block or cfg.blocks
    if str(target) not in int8_model.exit_heads:
        raise ValueError(f"exit_block {target} not in {cfg.exit_blocks}")

    nodes = []
    initializers = []

    def add_init(name: str, arr: np.ndarray) -> str:
        initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    def add_gemm(
        name: str,
        x_name: str,
        q_lin: nn.quantized.Linear,
        in_scale: float,
        signed_int8_relu: bool = False,
    ) -> Tuple[str, float]:
        wq, bq = q_lin._weight_bias()
        # ONNX Gemm without transB computes X @ W + B, so transpose (out, in) -> (in, out)
        w_f = wq.dequantize().numpy().astype(np.float32).T
        b_f = bq.detach().numpy().astype(np.float32) if bq is not None else np.zeros(w_f.shape[1], np.float32)
        w_name = add_init(f"{name}_W", w_f)
        b_name = add_init(f"{name}_B", b_f)
        out_name = f"{name}_out"
        # PyTorch quint8 post-ReLU uses [0, 255] (zp=0); RHB-Lite signed INT8 uses [0, 127].
        # Double the step size (halve multiplier) when targeting signed INT8 ReLU to avoid clipping.
        out_scale = float(q_lin.scale) * (2.0 if (signed_int8_relu and q_lin.zero_point == 0) else 1.0)
        nodes.append(helper.make_node(
            "Gemm",
            inputs=[x_name, w_name, b_name],
            outputs=[out_name],
            name=name,
            input_scale=1.0 / in_scale,
            output_scale=1.0 / out_scale,
            output_bitdepth=8,
            bias_bitdepth=cfg.bias_bits,
        ))
        return out_name, out_scale

    def add_relu(name: str, x_name: str, scale: float) -> str:
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Relu",
            inputs=[x_name],
            outputs=[out_name],
            name=name,
            input_scale=1.0 / scale,
            output_scale=1.0 / scale,
            output_bitdepth=8,
        ))
        return out_name

    def add_add(name: str, a_name: str, b_name: str, sa: float, sb: float, sout: float) -> str:
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Add",
            inputs=[a_name, b_name],
            outputs=[out_name],
            name=name,
            left_scale=1.0 / sa,
            right_scale=1.0 / sb,
            output_scale=1.0 / sout,
            output_bitdepth=8,
        ))
        return out_name

    def add_reshape(name: str, x_name: str, shape: Sequence[int], scale: float) -> str:
        s_name = add_init(f"{name}_shape", np.asarray(shape, dtype=np.int64))
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Reshape",
            inputs=[x_name, s_name],
            outputs=[out_name],
            name=name,
            input_scale=1.0 / scale,
            output_scale=1.0 / scale,
            output_bitdepth=8,
        ))
        return out_name

    def add_transpose(name: str, x_name: str, perm: Sequence[int], scale: float) -> str:
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Transpose",
            inputs=[x_name],
            outputs=[out_name],
            name=name,
            perm=list(perm),
            input_scale=1.0 / scale,
            output_scale=1.0 / scale,
            output_bitdepth=8,
        ))
        return out_name

    def add_pad_frames(name: str, x_name: str, left: int, right: int, scale: float) -> str:
        if left == 0 and right == 0:
            return x_name
        pads_name = add_init(f"{name}_pads", np.asarray([left, 0, right, 0], dtype=np.int64))
        val_name = add_init(f"{name}_val", np.asarray(0.0, dtype=np.float32))
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Pad",
            inputs=[x_name, pads_name, val_name],
            outputs=[out_name],
            name=name,
            mode="constant",
            input_scale=1.0 / scale,
            output_scale=1.0 / scale,
            output_bitdepth=8,
        ))
        return out_name

    def add_slice_frames(name: str, x_name: str, start: int, end: int, scale: float) -> str:
        starts = add_init(f"{name}_starts", np.asarray([start], dtype=np.int64))
        ends = add_init(f"{name}_ends", np.asarray([end], dtype=np.int64))
        axes = add_init(f"{name}_axes", np.asarray([0], dtype=np.int64))
        out_name = f"{name}_out"
        nodes.append(helper.make_node(
            "Slice",
            inputs=[x_name, starts, ends, axes],
            outputs=[out_name],
            name=name,
            input_scale=1.0 / scale,
            output_scale=1.0 / scale,
            output_bitdepth=8,
        ))
        return out_name

    w_len = cfg.window
    c_dim = cfg.channels
    in_scale = float(int8_model.input_scale.item())

    x_cur = "input"
    x_cur, cur_scale = add_gemm("patch_fc", x_cur, int8_model.patch[0], in_scale, signed_int8_relu=True)
    x_cur = add_relu("patch_relu", x_cur, cur_scale)

    for b_idx in range(target):
        blk = int8_model.encoder[b_idx]
        shift = blk.shift
        right = (-frames - shift) % w_len
        padded_len = frames + shift + right
        n_win = padded_len // w_len

        # Shifted-window token mixing: [frames, C] -> pad -> [n_win, W, C] -> [n_win, C, W] -> [n_win*C, W]
        t_pad = add_pad_frames(f"b{b_idx}_tok_pad", x_cur, shift, right, cur_scale)
        t_3d = add_reshape(f"b{b_idx}_tok_3d", t_pad, [n_win, w_len, c_dim], cur_scale)
        t_tr = add_transpose(f"b{b_idx}_tok_tr1", t_3d, [0, 2, 1], cur_scale)
        t_in = add_reshape(f"b{b_idx}_tok_2d", t_tr, [n_win * c_dim, w_len], cur_scale)

        t1, s_t1 = add_gemm(f"b{b_idx}_tok_fc1", t_in, blk.token_mlp[0], cur_scale, signed_int8_relu=True)
        t1 = add_relu(f"b{b_idx}_tok_relu", t1, s_t1)
        t2, s_t2 = add_gemm(f"b{b_idx}_tok_fc2", t1, blk.token_mlp[3], s_t1)

        t_u3d = add_reshape(f"b{b_idx}_tok_u3d", t2, [n_win, c_dim, w_len], s_t2)
        t_utr = add_transpose(f"b{b_idx}_tok_tr2", t_u3d, [0, 2, 1], s_t2)
        t_flat = add_reshape(f"b{b_idx}_tok_flat", t_utr, [padded_len, c_dim], s_t2)
        t_out = add_slice_frames(f"b{b_idx}_tok_slice", t_flat, shift, shift + frames, s_t2)

        s_tsum = float(blk.token_sum.scale)
        x_cur = add_add(f"b{b_idx}_tok_add", x_cur, t_out, cur_scale, s_t2, s_tsum)
        cur_scale = s_tsum

        # Channel mixing over [frames, C]
        c1, s_c1 = add_gemm(f"b{b_idx}_ch_fc1", x_cur, blk.channel_mlp[0], cur_scale, signed_int8_relu=True)
        c1 = add_relu(f"b{b_idx}_ch_relu", c1, s_c1)
        c2, s_c2 = add_gemm(f"b{b_idx}_ch_fc2", c1, blk.channel_mlp[3], s_c1)
        s_csum = float(blk.channel_sum.scale)
        x_cur = add_add(f"b{b_idx}_ch_add", x_cur, c2, cur_scale, s_c2, s_csum)
        cur_scale = s_csum

    logits_name, logits_scale = add_gemm(f"exit_{target}_head", x_cur, int8_model.exit_heads[str(target)], cur_scale)
    nodes.append(helper.make_node(
        "Softmax",
        inputs=[logits_name],
        outputs=["output"],
        name="final_softmax",
        axis=-1,
        input_scale=1.0 / logits_scale,
        output_scale=128.0,
        output_bitdepth=8,
    ))

    graph = helper.make_graph(
        nodes,
        name=f"{cfg.name}_exit{target}",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [frames, cfg.stride])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [frames, cfg.classes])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    # Standard onnx.checker rejects RHB-Lite custom quantization attributes
    # (input_scale, output_scale, left_scale, right_scale, output_bitdepth, bias_bitdepth).
    # Validate structural integrity on a copy stripped of custom attributes, then save annotated.
    custom_attrs = {
        "input_scale", "output_scale", "left_scale", "right_scale",
        "output_bitdepth", "bias_bitdepth",
    }
    stripped = onnx.ModelProto()
    stripped.CopyFrom(model)
    for node in stripped.graph.node:
        kept = [a for a in node.attribute if a.name not in custom_attrs]
        del node.attribute[:]
        node.attribute.extend(kept)
    onnx.checker.check_model(stripped)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return out_path


def create_aligned_mixer(
    preset: str = "aligned_w64_c64_b16",
    share_exit_head: bool = False,
    use_spu_softmax: bool = False,
) -> AlignedMultiExitMixerQAT:
    if preset not in MIXER_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'; choose from {sorted(MIXER_PRESETS)}")
    return AlignedMultiExitMixerQAT(
        MIXER_PRESETS[preset],
        share_exit_head=share_exit_head,
        use_spu_softmax=use_spu_softmax,
    )
