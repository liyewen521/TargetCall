#!/usr/bin/env python3
"""64x64 array-alignment analyzer and multi-gear silicon IVFS replay tool.

Reproduces the baseline numbers in main:test/analysis/ivfs_replay.py and
docs/ACCESS-Seq-Jetson-Energy.pptx, then evaluates:
  1. 64x64 systolic-array-aligned Pure INT8 Shifted-Window Mixers
     (W=64, C=64, B=12/16/18 and W=64, C=128, B=8/12) + elastic-depth exit.
  2. Multi-gear IVFS policies built from all 13 silicon operating points in
     docs/IVFS_PowerTest.pdf under both raw table values and physics-conservative
     CV^2f dynamic power scaling anchored to 0.803 V / 587.5 MHz.
  3. Microsecond on-chip IVFS vs. millisecond off-chip PMIC DVFS and
     2D (progressive-prefix x elastic-depth) streaming early-exit savings.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple


class Point(NamedTuple):
    name: str
    v: float
    hz: float
    idle_w: float
    load_w: float


# All 13 measured core points from docs/IVFS_PowerTest.pdf pp. 1-2
# (TVDD1 Voltage, Core Freq, Static Core Power, Dynamic Core Power).
# Load readings already include static/idle power.
SILICON_POINTS: Dict[str, Point] = {
    "0.602V": Point("0.602V/281M",  0.602,  281.25e6, 0.002, 0.007),
    "0.655V": Point("0.655V/356M",  0.655,  356.25e6, 0.049, 0.104),
    "0.703V": Point("0.703V/438M",  0.703,  437.50e6, 0.242, 0.313),
    "0.756V": Point("0.756V/513M",  0.756,  512.50e6, 0.217, 0.699),
    "0.803V": Point("0.803V/588M",  0.803,  587.50e6, 0.130, 0.992),
    "0.857V": Point("0.857V/663M",  0.857,  662.50e6, 0.160, 1.194),
    "0.904V": Point("0.904V/738M",  0.904,  737.50e6, 0.201, 1.385),
    "0.955V": Point("0.955V/800M",  0.955,  800.00e6, 0.255, 1.572),
    "1.005V": Point("1.005V/863M",  1.005,  862.50e6, 0.323, 1.773),
    "1.056V": Point("1.056V/925M",  1.056,  925.00e6, 0.421, 1.982),
    "1.108V": Point("1.108V/988M",  1.108,  987.50e6, 0.597, 2.205),
    "1.161V": Point("1.161V/1038M", 1.161, 1037.50e6, 1.035, 2.448),
    "1.220V": Point("1.220V/1113M", 1.220, 1112.50e6, 2.176, 2.703),
}

# Exact 384-read HG002 pilot trace from main:test/analysis/ivfs_replay.py
# (input_chunks, admitted_chunks) per 16 consecutive reads in filename order.
BATCH = 16
TRACE: Tuple[Tuple[int, int], ...] = (
    (992, 77), (1299, 205), (1614, 965), (1067, 320), (800, 512), (1062, 203),
    (1191, 280), (917, 335), (991, 677), (948, 362), (654, 280), (1825, 941),
    (1087, 303), (654, 145), (3127, 1036), (1291, 568), (518, 295), (1033, 522),
    (1274, 930), (796, 442), (415, 302), (729, 315), (911, 220), (1748, 1190),
)
READS = BATCH * len(TRACE)  # 384
TOTAL_CHUNKS = sum(total for total, _ in TRACE)  # 26,943
ADMITTED_CHUNKS = sum(acc for _, acc in TRACE)   # 11,425

# Full basecaller (Bonito default) cost per 3,996-sample chunk from ivfs_replay.py
DECODE_SPEC = (12_933_410_976, 3_780_216)

# Published Jetson Xavier NX reference device energy (mJ/read, 244,205 samples/read)
# from Grzesik & Mrozek, ICCS 2021, summarized in docs/ACCESS-Seq-Jetson-Energy.pptx.
JETSON_FAST_MJ = 619.0
JETSON_HAC_MJ = 7886.0

# Default architecture presets for 64x64 array-alignment exploration.
ARCH_PRESETS: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("baseline_w32_c96_b12",        96, 32, 12, 1),
    ("baseline_w32p2_c96_b12",      96, 32, 12, 2),
    ("aligned_w64_c64_b12",         64, 64, 12, 1),
    ("aligned_w64_c64_b16",         64, 64, 16, 1),
    ("aligned_w64_c64_b18",         64, 64, 18, 1),
    ("aligned_w64_c128_b8",        128, 64,  8, 1),
    ("aligned_w64_c128_b12",       128, 64, 12, 1),
    ("aligned_w64_c64_b16_exit8",   64, 64,  8, 1),
    ("aligned_w64_c64_b12_exit6",   64, 64,  6, 1),
    ("aligned_w64_c128_b8_exit4",  128, 64,  4, 1),
)


def cv2f_conservative_point(point: Point, ref: Optional[Point] = None) -> Point:
    """Compute a conservative upper bound on dynamic load power via P_dyn ~ V^2 * f.

    Useful for near-threshold points (0.655 V, 0.703 V) whose table dynamic currents
    drop faster than pure CV^2f scaling from 0.803 V, guarding against lower switching
    activity in the characterization test pattern.
    """
    ref = ref or SILICON_POINTS["0.803V"]
    dyn_ref = ref.load_w - ref.idle_w
    dyn_est = dyn_ref * (point.v / ref.v) ** 2 * (point.hz / ref.hz)
    return Point(
        name=f"{point.name}[CV2f]",
        v=point.v,
        hz=point.hz,
        idle_w=point.idle_w,
        load_w=max(point.load_w, point.idle_w + dyn_est),
    )


def analyze_mixer_architecture(
    name: str,
    channels: int,
    window: int,
    blocks: int,
    pack_windows: int = 1,
    frames: int = 1332,
    stride: int = 3,
    classes: int = 5,
    array_dim: int = 64,
    sram_mb: float = 4.5,
    extra_exit_heads: int = 0,
) -> Dict[str, object]:
    """Compute exact MACs, 64x64 array cycles, utilization, SRAM and latency.

    Matches the tiling convention in main:test/analysis/ivfs_replay.py:
      each linear output position uses ceil(K / array_dim) * ceil(N / array_dim) cycles.
    """
    layers = [("patch", frames, stride, channels, None)]
    for i in range(blocks):
        shift = (window // 2) if (i % 2) else 0
        right = (-frames - shift) % window
        n_win = (frames + shift + right) // window
        if pack_windows > 1:
            m_pack = math.ceil(n_win / pack_windows) * channels
            k_pack = window * pack_windows
            layers.append((f"b{i}.tok1", n_win * channels, window, window, (m_pack, k_pack, k_pack)))
            layers.append((f"b{i}.tok2", n_win * channels, window, window, (m_pack, k_pack, k_pack)))
        else:
            layers.append((f"b{i}.tok1", n_win * channels, window, window, None))
            layers.append((f"b{i}.tok2", n_win * channels, window, window, None))
        layers.append((f"b{i}.ch1", frames, channels, channels, None))
        layers.append((f"b{i}.ch2", frames, channels, channels, None))
    layers.append(("dec", frames, channels, classes, None))

    tot_macs = tot_cycles = 0
    tok_macs = tok_cyc = ch_macs = ch_cyc = other_cyc = 0
    params_w = params_b = 0

    for lname, m_pos, k_in, n_out, packed in layers:
        macs = m_pos * k_in * n_out
        if packed is not None:
            mp, kp, np_ = packed
            cyc = mp * math.ceil(kp / array_dim) * math.ceil(np_ / array_dim)
        else:
            cyc = m_pos * math.ceil(k_in / array_dim) * math.ceil(n_out / array_dim)
        tot_macs += macs
        tot_cycles += cyc
        if ".tok" in lname:
            tok_macs += macs
            tok_cyc += cyc
        elif ".ch" in lname:
            ch_macs += macs
            ch_cyc += cyc
        else:
            other_cyc += cyc
        params_w += k_in * n_out
        params_b += n_out

    # Optional additional early-exit CTC heads (Linear(C, classes)) stored in SRAM
    params_w += extra_exit_heads * channels * classes
    params_b += extra_exit_heads * classes

    weight_kb = params_w / 1024.0
    meta_kb = (params_b * 2 + params_b * 4) / 1024.0  # INT16 bias + FP32 scale
    # Peak activation SRAM for batch=1: 3 buffers (input, residual, workspace) of INT8
    act_kb = 3 * (frames + window) * channels / 1024.0
    total_sram_kb = weight_kb + meta_kb + act_kb
    array_macs_per_cycle = array_dim * array_dim

    return {
        "name": name,
        "channels": channels,
        "window": window,
        "blocks": blocks,
        "pack_windows": pack_windows,
        "macs": tot_macs,
        "cycles": tot_cycles,
        "util_pct": 100.0 * tot_macs / (array_macs_per_cycle * tot_cycles),
        "token_util_pct": 100.0 * tok_macs / (array_macs_per_cycle * tok_cyc) if tok_cyc else 0.0,
        "channel_util_pct": 100.0 * ch_macs / (array_macs_per_cycle * ch_cyc) if ch_cyc else 0.0,
        "token_cycles": tok_cyc,
        "channel_cycles": ch_cyc,
        "other_cycles": other_cyc,
        "params": params_w + params_b,
        "weight_kb": weight_kb,
        "meta_kb": meta_kb,
        "act_kb": act_kb,
        "total_sram_kb": total_sram_kb,
        "sram_pct": 100.0 * total_sram_kb / (sram_mb * 1024.0),
        "receptive_window_samples": window * stride,
        "latency_ms_0655v": 1e3 * tot_cycles / SILICON_POINTS["0.655V"].hz,
        "latency_ms_0703v": 1e3 * tot_cycles / SILICON_POINTS["0.703V"].hz,
        "latency_ms_0803v": 1e3 * tot_cycles / SILICON_POINTS["0.803V"].hz,
        "latency_ms_1005v": 1e3 * tot_cycles / SILICON_POINTS["1.005V"].hz,
    }


def stage_power(point: Point, macs: int, cycles: int, alpha: float = 0.3) -> float:
    """Active core power interpolated between measured idle and full-array load."""
    util = macs / (4096.0 * cycles)
    scale = alpha + (1.0 - alpha) * util
    return point.idle_w + (point.load_w - point.idle_w) * scale


def make_prevalence_trace(
    prevalence: float,
    target_retention: float = 146.0 / 151.0,
    fp_rate: float = 4.0 / 156.0,
    base_trace: Sequence[Tuple[int, int]] = TRACE,
) -> Tuple[List[Tuple[int, float]], float]:
    """Scale admitted chunks per batch by target prevalence, retention, and FP rate."""
    admit_rate = prevalence * target_retention + (1.0 - prevalence) * fp_rate
    return [(total, total * admit_rate) for total, _ in base_trace], admit_rate


def replay_ivfs(
    trace: Sequence[Tuple[float, float]],
    screen_spec: Tuple[int, int],
    decode_spec: Tuple[int, int],
    active_gears: Sequence[Point],
    idle_gear: Point,
    rate: float = 2.0,
    alpha: float = 0.3,
    switch_us: float = 10.0,
    full_only: bool = False,
    screen_frac: float = 1.0,
    proactive_early_exit: bool = True,
    fixed_horizon: Optional[float] = None,
) -> Dict[str, object]:
    """Replay a batched nanopore trace on a multi-gear IVFS compute core.

    When ``proactive_early_exit=True``, screening reserves decoder time only for
    expected/predicted high-confidence admissions plus a safety margin instead of
    assuming 100% of reads will pass (while ``proactive_early_exit=False`` preserves
    the exact worst-case 100%-pass reserve of main:test/analysis/ivfs_replay.py).
    """
    period = BATCH / rate
    switch_s = switch_us * 1e-6
    fastest = max(active_gears, key=lambda p: p.hz)
    finish = busy = joules = 0.0
    late = switches = 0
    max_batch_latency = 0.0
    gear_busy_s = {p.name: 0.0 for p in set(list(active_gears) + [idle_gear])}

    for i, (total, accepted) in enumerate(trace):
        arrival = i * period
        finish = max(finish, arrival)
        deadline = (i + 1) * period
        if full_only:
            stages = [(decode_spec, float(total), 0.0)]
        else:
            if proactive_early_exit:
                # Early-exit confidence informs decoder load ahead of full decoding
                # (use accepted chunks with a 15% safety margin, capped at total).
                est_decode = min(float(total), float(accepted) * 1.15)
                reserve = est_decode * decode_spec[1] / fastest.hz
            else:
                reserve = float(total) * decode_spec[1] / fastest.hz
            stages = [
                (screen_spec, float(total) * screen_frac, reserve),
                (decode_spec, float(accepted), 0.0),
            ]

        for (macs, cycles), count, reserve in stages:
            if count <= 0.0:
                continue
            chosen = None
            best_net_j = float("inf")
            for p in active_gears:
                sw_cnt = 2 if p != idle_gear else 0
                sw_t = sw_cnt * switch_s
                dur = count * cycles / p.hz
                if finish + sw_t + dur + reserve <= deadline + 1e-12:
                    watts = stage_power(p, macs, cycles, alpha)
                    sw_watts = max(p.load_w, idle_gear.load_w)
                    stage_j = dur * watts + sw_t * sw_watts
                    # Objective over a fixed common horizon: active + switch energy
                    # minus the idle energy displaced during (dur + sw_t).
                    net_j = stage_j - (dur + sw_t) * idle_gear.idle_w
                    if net_j < best_net_j:
                        best_net_j = net_j
                        chosen = (p, sw_cnt, sw_t, dur, stage_j)
            if chosen is None:
                p = fastest
                sw_cnt = 2 if p != idle_gear else 0
                sw_t = sw_cnt * switch_s
                dur = count * cycles / p.hz
                watts = stage_power(p, macs, cycles, alpha)
                sw_watts = max(p.load_w, idle_gear.load_w)
                stage_j = dur * watts + sw_t * sw_watts
                chosen = (p, sw_cnt, sw_t, dur, stage_j)

            p, sw_cnt, sw_t, dur, stage_j = chosen
            switches += sw_cnt
            finish += sw_t + dur
            busy += sw_t + dur
            joules += stage_j
            gear_busy_s[p.name] += dur

        max_batch_latency = max(max_batch_latency, finish - arrival)
        late += int(finish > deadline + 1e-9)

    reads = BATCH * len(trace)
    horizon = fixed_horizon if fixed_horizon is not None else max(reads / rate, finish)
    idle_time = max(0.0, horizon - busy)
    idle_j = idle_time * idle_gear.idle_w
    total_j = joules + idle_j
    return {
        "busy_s": busy,
        "finish_s": finish,
        "horizon_s": horizon,
        "reads_per_s": reads / finish,
        "peak_reads_per_s": reads / busy if busy > 0 else float("inf"),
        "late_batches": late,
        "max_batch_latency_s": max_batch_latency,
        "switches": switches,
        "mj_per_read": 1000.0 * total_j / reads,
        "active_mj_per_read": 1000.0 * joules / reads,
        "idle_mj_per_read": 1000.0 * idle_j / reads,
        "idle_duty_pct": 100.0 * idle_time / horizon if horizon > 0 else 0.0,
        "gear_busy_s": gear_busy_s,
    }


def self_check() -> None:
    """Assert exact agreement with ivfs_replay.py and docs/ACCESS-Seq-Jetson-Energy.pptx."""
    base = analyze_mixer_architecture("baseline_w32_c96_b12", channels=96, window=32, blocks=12)
    assert base["macs"] == 395_910_144, f"MAC mismatch: {base['macs']}"
    assert base["cycles"] == 231_120, f"Cycle mismatch: {base['cycles']}"

    p756, p803 = SILICON_POINTS["0.756V"], SILICON_POINTS["0.803V"]
    screen_base = (base["macs"], base["cycles"])
    r_full = replay_ivfs(TRACE, screen_base, DECODE_SPEC, [p803], p803, rate=2.0,
                         full_only=True, proactive_early_exit=False)
    horizon = r_full["horizon_s"]
    r_fh = replay_ivfs(TRACE, screen_base, DECODE_SPEC, [p803], p803, rate=2.0,
                       proactive_early_exit=False, fixed_horizon=horizon)
    r_fl = replay_ivfs(TRACE, screen_base, DECODE_SPEC, [p756], p756, rate=2.0,
                       proactive_early_exit=False, fixed_horizon=horizon)
    r_ad = replay_ivfs(TRACE, screen_base, DECODE_SPEC, [p756, p803], p803, rate=2.0,
                       proactive_early_exit=False, fixed_horizon=horizon)

    for label, got, exp in (
        ("full", r_full["mj_per_read"], 410.39),
        ("fixed-high", r_fh["mj_per_read"], 226.20),
        ("fixed-low", r_fl["mj_per_read"], 212.96),
        ("adaptive", r_ad["mj_per_read"], 198.21),
    ):
        assert abs(got - exp) < 0.01, f"{label}: got {got:.3f}, expected {exp:.2f}"

    for prev, exp in ((0.10, 110.86), (0.01, 88.35), (0.001, 86.10)):
        tr, _ = make_prevalence_trace(prev)
        r = replay_ivfs(tr, screen_base, DECODE_SPEC, [p756, p803], p803, rate=2.0,
                        proactive_early_exit=False, fixed_horizon=horizon)
        assert abs(r["mj_per_read"] - exp) < 0.01, f"prev={prev}: got {r['mj_per_read']:.3f}, expected {exp:.2f}"


def run_full_report(
    rate: float = 2.0,
    pmic_switch_ms: float = 5.0,
    prefix_chunks: float = 7.0,
) -> Dict[str, object]:
    """Build complete architecture, prevalence, and rate-stress tables."""
    self_check()
    arch_rows = [analyze_mixer_architecture(*cfg) for cfg in ARCH_PRESETS]
    base_arch = arch_rows[0]
    base_spec = (base_arch["macs"], base_arch["cycles"])
    aligned_arch = next(r for r in arch_rows if r["name"] == "aligned_w64_c64_b16")
    aligned_spec = (aligned_arch["macs"], aligned_arch["cycles"])
    aligned_exit8 = next(r for r in arch_rows if r["name"] == "aligned_w64_c64_b16_exit8")
    aligned_exit8_spec = (aligned_exit8["macs"], aligned_exit8["cycles"])
    wide8_arch = next(r for r in arch_rows if r["name"] == "aligned_w64_c128_b8")
    wide8_exit4 = next(r for r in arch_rows if r["name"] == "aligned_w64_c128_b8_exit4")
    wide8_exit4_spec = (wide8_exit4["macs"], wide8_exit4["cycles"])

    p602 = SILICON_POINTS["0.602V"]
    p655 = SILICON_POINTS["0.655V"]
    p703 = SILICON_POINTS["0.703V"]
    p756 = SILICON_POINTS["0.756V"]
    p803 = SILICON_POINTS["0.803V"]
    p1005 = SILICON_POINTS["1.005V"]
    p655_c = cv2f_conservative_point(p655)
    p703_c = cv2f_conservative_point(p703)

    r_full = replay_ivfs(TRACE, base_spec, DECODE_SPEC, [p803], p803, rate=rate,
                         full_only=True, proactive_early_exit=False)
    horizon = r_full["horizon_s"]
    prefix_frac = prefix_chunks / (TOTAL_CHUNKS / READS)

    prevalence_results = {}
    for prev in (0.10, 0.01, 0.001):
        tr_old, adm_old = make_prevalence_trace(prev, recall := 146.0 / 151.0, fp_rate=4.0 / 156.0)
        tr_fp03, adm_fp03 = make_prevalence_trace(prev, recall, fp_rate=0.003)
        tr_prog, adm_prog = make_prevalence_trace(prev, target_retention=0.9199, fp_rate=0.0012)

        cases = [
            ("repo_baseline_2gear",
             replay_ivfs(tr_old, base_spec, DECODE_SPEC, [p756, p803], p803,
                         rate=rate, proactive_early_exit=False, fixed_horizon=horizon)),
            ("algo_only_aligned_exit50_fp03_2gear",
             replay_ivfs(tr_fp03, aligned_exit8_spec, DECODE_SPEC, [p756, p803], p803,
                         rate=rate, proactive_early_exit=True, fixed_horizon=horizon)),
            ("aligned_exit50_fp03_pmic5ms_0655_cv2f",
             replay_ivfs(tr_fp03, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                         rate=rate, switch_us=pmic_switch_ms * 1000.0,
                         proactive_early_exit=True, fixed_horizon=horizon)),
            ("aligned_exit50_fp03_ivfs10us_0703_raw",
             replay_ivfs(tr_fp03, aligned_exit8_spec, DECODE_SPEC, [p703, p803, p1005], p803,
                         rate=rate, proactive_early_exit=True, fixed_horizon=horizon)),
            ("aligned_exit50_fp03_ivfs10us_0655_cv2f",
             replay_ivfs(tr_fp03, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                         rate=rate, proactive_early_exit=True, fixed_horizon=horizon)),
            ("aligned_exit50_fp03_ivfs10us_0655_raw",
             replay_ivfs(tr_fp03, aligned_exit8_spec, DECODE_SPEC, [p655, p803, p1005], p655,
                         rate=rate, proactive_early_exit=True, fixed_horizon=horizon)),
            ("wide8_exit50_fp03_ivfs10us_0655_cv2f",
             replay_ivfs(tr_fp03, wide8_exit4_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                         rate=rate, proactive_early_exit=True, fixed_horizon=horizon)),
            ("2d_prefix6s_exit50_ivfs10us_0655_cv2f",
             replay_ivfs(tr_prog, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                         rate=rate, screen_frac=prefix_frac,
                         proactive_early_exit=True, fixed_horizon=horizon)),
            ("2d_prefix6s_exit50_ivfs10us_0655_cv2f_0602sleep",
             replay_ivfs(tr_prog, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p602,
                         rate=rate, screen_frac=prefix_frac,
                         proactive_early_exit=True, fixed_horizon=horizon)),
        ]
        prevalence_results[f"{prev * 100:.1f}%"] = {
            "admit_old": adm_old,
            "admit_fp03": adm_fp03,
            "admit_prog": adm_prog,
            "full_decode_mj": r_full["mj_per_read"],
            "cases": dict(cases),
        }

    # Rate & PMIC-vs-IVFS stress sweep at 1% target prevalence
    tr_1_old, _ = make_prevalence_trace(0.01, 146.0 / 151.0, 4.0 / 156.0)
    tr_1_new, _ = make_prevalence_trace(0.01, 146.0 / 151.0, 0.003)
    tr_1_2d, _ = make_prevalence_trace(0.01, 0.9199, 0.0012)
    stress_rows = []
    for r_in in (2, 4, 8, 12, 16, 20, 30, 50):
        stress_rows.append({
            "rate": r_in,
            "repo_2gear": replay_ivfs(
                tr_1_old, base_spec, DECODE_SPEC, [p756, p803], p803,
                rate=float(r_in), proactive_early_exit=False),
            "pmic_5ms": replay_ivfs(
                tr_1_new, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                rate=float(r_in), switch_us=pmic_switch_ms * 1000.0, proactive_early_exit=True),
            "ivfs_10us_aligned_exit50": replay_ivfs(
                tr_1_new, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                rate=float(r_in), switch_us=10.0, proactive_early_exit=True),
            "ivfs_10us_2d_exit": replay_ivfs(
                tr_1_2d, aligned_exit8_spec, DECODE_SPEC, [p655_c, p803, p1005], p655_c,
                rate=float(r_in), switch_us=10.0, screen_frac=prefix_frac, proactive_early_exit=True),
        })

    # Per-read ReadUntil streaming comparison: 10 us on-chip IVFS vs 5 ms off-chip PMIC DVFS
    # Model 384 individual reads (each avg 7 chunks under 6s prefix, 1% target prevalence,
    # idle at 0.602 V 2 mW retention rail, waking per read for 2D screening / target decode).
    avg_read_chunks = TOTAL_CHUNKS / READS
    admit_1pct = 0.01 * 0.9199 + 0.99 * 0.0012
    single_read_trace = [(avg_read_chunks, avg_read_chunks * admit_1pct) for _ in range(READS)]
    readuntil_rows = []
    for r_in in (2, 10, 30, 50):
        # Single-read period = 1 / r_in (BATCH_1 = 1)
        period_1 = 1.0 / r_in
        row_ru = {"rate": r_in}
        for label, sw_us in (("ivfs_10us", 10.0), ("pmic_5ms", pmic_switch_ms * 1000.0)):
            # Replay with BATCH=1 by scaling rate by BATCH (since replay_ivfs uses period = BATCH / rate)
            res = replay_ivfs(
                single_read_trace,
                aligned_exit8_spec,
                DECODE_SPEC,
                [p655_c, p803, p1005],
                p602,
                rate=float(r_in) * BATCH,
                switch_us=sw_us,
                screen_frac=prefix_frac,
                proactive_early_exit=True,
            )
            # Re-normalize per-read stats for 384 reads over horizon = max(384 / r_in, finish)
            horizon_ru = max(READS / float(r_in), res["finish_s"])
            idle_t = max(0.0, horizon_ru - res["busy_s"])
            active_j = res["active_mj_per_read"] * (BATCH * len(single_read_trace)) / 1000.0
            tot_mj = 1000.0 * (active_j + idle_t * p602.idle_w) / READS
            row_ru[label] = {
                "late_reads": res["late_batches"],
                "mj_per_read": tot_mj,
                "active_plus_sw_mj": 1000.0 * active_j / READS,
                "max_read_latency_ms": res["max_batch_latency_s"] * 1e3,
                "switches": res["switches"],
            }
        readuntil_rows.append(row_ru)

    return {
        "architectures": arch_rows,
        "full_decode_baseline": r_full,
        "prevalence": prevalence_results,
        "stress_1pct": stress_rows,
        "readuntil_ivfs_vs_pmic_1pct": readuntil_rows,
    }


def print_report(report: Dict[str, object]) -> None:
    arch_rows = report["architectures"]
    base_cyc = arch_rows[0]["cycles"]
    print("=== 1. 64x64 ARRAY-ALIGNED MIXER COMPARISON ===")
    hdr = (f"{'Architecture':<28} {'MAC(M)':>7} {'Cycles':>8} {'Spd':>6} {'Util%':>6} "
           f"{'ParamK':>7} {'SRAM%':>6} {'0.655V':>8} {'0.803V':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in arch_rows:
        print(f"{r['name']:<28} {r['macs']/1e6:7.2f} {r['cycles']:8,} {base_cyc/r['cycles']:5.2f}x "
              f"{r['util_pct']:5.1f}% {r['params']/1e3:7.1f} {r['sram_pct']:5.1f}% "
              f"{r['latency_ms_0655v']:6.3f}ms {r['latency_ms_0803v']:6.3f}ms")

    print("\n=== 2. TARGET PREVALENCE ENERGY ABLATION (mJ/read, rate=2 reads/s) ===")
    for prev_key, block in report["prevalence"].items():
        full_mj = block["full_decode_mj"]
        repo_mj = block["cases"]["repo_baseline_2gear"]["mj_per_read"]
        print(f"\n--- Target Prevalence: {prev_key} ---")
        hdr2 = f"{'Policy':<48} {'Busy(s)':>7} {'Total':>7} {'Act':>6} {'Idle':>6} {'vsFull':>7} {'vsRepo':>7}"
        print(hdr2)
        print("-" * len(hdr2))
        for cname, c in block["cases"].items():
            print(f"{cname:<48} {c['busy_s']:7.2f} {c['mj_per_read']:7.2f} "
                  f"{c['active_mj_per_read']:6.2f} {c['idle_mj_per_read']:6.2f} "
                  f"{full_mj/c['mj_per_read']:6.2f}x {repo_mj/c['mj_per_read']:6.2f}x")

    print("\n=== 3. ARRIVAL-RATE STRESS TEST (1% Target Prevalence) ===")
    hdr3 = f"{'Rate':>5} | {'Repo 2-gear (late/mJ)':<24} | {'PMIC 5ms (late/mJ)':<22} | {'IVFS 10us (late/mJ)':<22} | {'2D+IVFS (late/mJ)':<22}"
    print(hdr3)
    print("-" * len(hdr3))
    for row in report["stress_1pct"]:
        a = row["repo_2gear"]
        b = row["pmic_5ms"]
        c = row["ivfs_10us_aligned_exit50"]
        d = row["ivfs_10us_2d_exit"]
        print(f"{row['rate']:3d}/s | late={a['late_batches']:2d}  {a['mj_per_read']:6.2f} mJ       "
              f"| late={b['late_batches']:2d}  {b['mj_per_read']:6.2f} mJ     "
              f"| late={c['late_batches']:2d}  {c['mj_per_read']:6.2f} mJ     "
              f"| late={d['late_batches']:2d}  {d['mj_per_read']:6.2f} mJ")

    print("\n=== 4. PER-READ READUNTIL STREAMING: ON-CHIP 10us IVFS vs OFF-CHIP 5ms PMIC (1% target, 0.602V sleep) ===")
    hdr4 = f"{'Rate':>5} | {'10us IVFS (late / mJ / maxLat)':<34} | {'5ms PMIC (late / mJ / maxLat)':<34} | {'IVFS Energy Gain':>16}"
    print(hdr4)
    print("-" * len(hdr4))
    for row in report["readuntil_ivfs_vs_pmic_1pct"]:
        iv = row["ivfs_10us"]
        pm = row["pmic_5ms"]
        gain = pm["mj_per_read"] / iv["mj_per_read"]
        print(f"{row['rate']:3d}/s | late={iv['late_reads']:3d}  {iv['mj_per_read']:6.2f} mJ  {iv['max_read_latency_ms']:7.2f} ms   "
              f"| late={pm['late_reads']:3d}  {pm['mj_per_read']:6.2f} mJ  {pm['max_read_latency_ms']:7.2f} ms   "
              f"| {gain:15.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=2.0, help="offered input reads/s")
    parser.add_argument("--pmic-switch-ms", type=float, default=5.0,
                        help="off-chip PMIC DVFS transition latency in ms")
    parser.add_argument("--prefix-chunks", type=float, default=7.0,
                        help="chunks screened per read under 6s progressive prefix budget")
    parser.add_argument("--self-check", action="store_true",
                        help="verify baseline reproduction and exit")
    parser.add_argument("--json-out", type=Path, help="optional path to save full JSON results")
    args = parser.parse_args()

    if args.self_check:
        self_check()
        print("self_check passed: exact match with ivfs_replay.py and Geneva PPT slide 7.")
        return

    report = run_full_report(
        rate=args.rate,
        pmic_switch_ms=args.pmic_switch_ms,
        prefix_chunks=args.prefix_chunks,
    )
    print_report(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
