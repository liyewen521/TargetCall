"""Replay the 384-read HG002 pilot on a hypothetical single IVFS compute core.

Only the two idle/load power pairs are silicon measurements. The trace is
aggregated from software decisions. Timing, switching and energy are estimates.
"""
import argparse
from math import isfinite
from typing import NamedTuple


class Point(NamedTuple):
    hz: float
    idle_w: float
    load_w: float


# docs/IVFS_PowerTest.pdf (on access_ivfs) pp. 1–2, TVDD1 0.756 V and 0.803 V.
# The load reading already includes idle power.
LOW = Point(512.5e6, 0.217, 0.699)
HIGH = Point(587.5e6, 0.130, 0.992)

# (MACs, tiled cycles) per 3,996-sample chunk. Each linear or convolution
# output position uses ceil(reduction/64) * ceil(outputs/64) array cycles.
# Grouped convolutions assume independent input streams across output groups.
SCREEN = (395_910_144, 231_120)
DECODE = (12_933_410_976, 3_780_216)

# (input chunks, admitted chunks) per 16 consecutive reads in filename order.
# Include all 384 reads, including those without a confident reference label.
BATCH = 16
TRACE = (
    (992, 77), (1299, 205), (1614, 965), (1067, 320), (800, 512), (1062, 203),
    (1191, 280), (917, 335), (991, 677), (948, 362), (654, 280), (1825, 941),
    (1087, 303), (654, 145), (3127, 1036), (1291, 568), (518, 295), (1033, 522),
    (1274, 930), (796, 442), (415, 302), (729, 315), (911, 220), (1748, 1190),
)


def replay(policy, period, alpha, switch_s):
    idle = LOW if policy == 'fixed-low' else HIGH
    finish = busy = joules = 0.0
    late = switches = 0
    for i, (total, accepted) in enumerate(TRACE):
        finish = max(finish, i * period)
        deadline = (i + 1) * period
        if policy == 'full':
            stages = [(DECODE, total, 0)]
        else:
            # At screening time only the input size is known. Reserve enough
            # time for every read to pass, then use the actual decoder queue.
            reserve = total * DECODE[1] / HIGH.hz
            stages = [(SCREEN, total, reserve), (DECODE, accepted, 0)]
        for (macs, cycles), count, reserve in stages:
            point = idle
            if policy == 'adaptive':
                low_time = count * cycles / LOW.hz + 2 * switch_s
                if finish + low_time + reserve <= deadline:
                    point = LOW
                    switches += 2
                    finish += 2 * switch_s
                    busy += 2 * switch_s
                    joules += 2 * switch_s * HIGH.load_w
            duration = count * cycles / point.hz
            utilization = macs / (4096 * cycles)
            scale = alpha + (1 - alpha) * utilization
            watts = point.idle_w + (point.load_w - point.idle_w) * scale
            finish += duration
            busy += duration
            joules += duration * watts
        late += finish > deadline
    return finish, busy, joules, idle.idle_w, late, switches


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rate', type=float, default=2, help='offered input reads/s')
    parser.add_argument('--alpha', type=float, default=0.3, help='utilization-independent dynamic fraction')
    parser.add_argument('--switch-us', type=float, default=10, help='stall per voltage transition')
    args = parser.parse_args()
    if not all(map(isfinite, vars(args).values())) or not (
        args.rate > 0 and 0 <= args.alpha <= 1 and args.switch_us >= 0
    ):
        parser.error('require rate > 0, 0 <= alpha <= 1 and switch-us >= 0')
    reads = BATCH * len(TRACE)
    cases = {p: replay(p, BATCH / args.rate, args.alpha, args.switch_us * 1e-6)
             for p in ('full', 'fixed-high', 'fixed-low', 'adaptive')}
    # Charge every policy for the same horizon, including queue drain.
    horizon = max(reads / args.rate, max(row[0] for row in cases.values()))
    print(f'Modeled core only, {reads} inputs, common energy window {horizon:.3f} s')
    print('policy       busy_s  finish_s  reads/s  late_batches  switches  mJ/input')
    for policy, (finish, busy, joules, idle_w, late, switches) in cases.items():
        energy = joules + (horizon - busy) * idle_w
        print(f'{policy:11} {busy:7.2f} {finish:9.2f} {reads / finish:8.3f}'
              f' {late:13} {switches:9} {1000 * energy / reads:9.3f}')
