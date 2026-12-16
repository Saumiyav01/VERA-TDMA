"""Derive the interference ramp below the detection thresholds.

    python benchmarks/calibrate_ramp.py                 # print the curves and the fit
    python benchmarks/calibrate_ramp.py --write         # update the table in src/
    python benchmarks/calibrate_ramp.py --sensitivity   # vary each assumption

The planner needs the share of airtime (or rate) radio ``v`` loses to radio ``u``
when ``u`` arrives ``d`` dB below the threshold at which ``v`` must defer. Two
things can happen:

* ``v`` still detects the preamble and defers. IEEE 802.11 asks for detection with
  at least 90% probability at the threshold; below it the probability falls as a
  normal distribution of the received level.
* ``v`` does not defer. Both transmit, and ``u`` adds to the noise at ``v``'s
  receiver, which costs rate: the MCS steps down.

    loss(d) = P(defer) + (1 - P(defer)) * (1 - rate(SINR) / rate(SNR))

This is an analytic model with the assumptions in ``Assumptions``. It is not a
measurement and not a packet-level simulation, so it can replace a guess but not
chipset data.
"""

import argparse
import math
import sys
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

TABLE = (
    Path(__file__).resolve().parents[1]
    / "src/vera_tdma/rrm/data/interference_ramp_us.yaml"
)

PRIMARY_DBM = -82  # per 20 MHz; a wider signal has the same density at its threshold
SECONDARY_DBM = -72
SWEEP_DB = 15
SEGMENTS = 5  # straight pieces per ramp, plus the tail

# 802.11ax, 20 MHz, one stream: minimum sensitivity in dBm and bits per subcarrier.
MCS = (
    (-82, 0.5),
    (-79, 1.0),
    (-77, 1.5),
    (-74, 2.0),
    (-70, 3.0),
    (-66, 4.0),
    (-65, 4.5),
    (-64, 5.0),
    (-59, 6.0),
    (-57, 20 / 3),
    (-54, 7.5),
    (-52, 25 / 3),
)
# The standard's sensitivities assume a 10 dB noise figure and 5 dB of losses on
# top of the thermal noise of 20 MHz (-101 dBm), so this converts them to SNR.
SENSITIVITY_TO_SNR_DB = 101 - 10 - 5


@dataclass(frozen=True)
class Assumptions:
    """Everything the curve depends on besides the standard."""

    detect_at_threshold: float = 0.9
    level_spread_db: float = 3.0  # standard deviation of the received level
    noise_figure_db: float = 7.0
    strongest_signal_dbm: int = -50  # wanted signal: evenly spread over this range
    weakest_signal_dbm: int = -70


BASE = Assumptions()


def deferral(offset_db: float, given: Assumptions = BASE) -> float:
    """Probability that ``v`` defers to a signal ``offset_db`` below the threshold."""
    # Bisection for the normal quantile keeps this free of dependencies.
    low, high = -10.0, 10.0
    for _ in range(80):
        middle = (low + high) / 2
        if _above(middle) > given.detect_at_threshold:
            low = middle
        else:
            high = middle
    return _above(low + offset_db / given.level_spread_db)


def rate_loss(interference_dbm: float, given: Assumptions = BASE) -> float:
    """Average share of rate lost when the interferer transmits at the same time."""
    noise = _milliwatt(-174 + 10 * math.log10(20e6) + given.noise_figure_db)
    floor = _decibel(noise + _milliwatt(interference_dbm))
    lost = []
    for signal in range(given.weakest_signal_dbm, given.strongest_signal_dbm + 1):
        clean = _rate(signal - _decibel(noise))
        lost.append(1 - _rate(signal - floor) / clean if clean else 0.0)
    return sum(lost) / len(lost)


def loss_curve(
    threshold_dbm: int, given: Assumptions = BASE, up_to_db: int = SWEEP_DB
) -> list[float]:
    """Loss at 0, 1, 2, ... dB below the threshold. At the threshold it is total."""
    curve = [1.0]
    for offset in range(1, up_to_db + 1):
        defers = deferral(offset, given)
        loss = defers + (1 - defers) * rate_loss(threshold_dbm - offset, given)
        curve.append(min(loss, curve[-1]))  # MCS steps must not make it rise
    return curve


def fit(curve: list[float], segments: int = SEGMENTS) -> dict[int, int]:
    """Best piecewise-linear fit through points of the curve, as ``{dB: milli}``.

    Dynamic programming over all choices of breakpoints, for the least maximum
    error. Beyond the sweep the last piece goes on to zero, so there is no jump.
    """
    points = [round(1000 * value) for value in curve]
    last = len(points) - 1

    def error(a: int, b: int) -> int:
        """Largest error of the straight piece from a to b, scaled to an integer."""
        return max(
            abs((points[b] - points[a]) * (i - a) + (points[a] - points[i]) * (b - a))
            * (720720 // (b - a))
            for i in range(a, b + 1)
        )

    best = {0: (0, (0,))}
    for _ in range(segments):
        step = dict(best)
        for a, (worst, path) in best.items():
            for b in range(a + 1, last + 1):
                option = (max(worst, error(a, b)), (*path, b))
                if b not in step or option < step[b]:
                    step[b] = option
        best = step
    path = best[last][1]
    ramp = {offset: points[offset] for offset in path}
    slope_rise, slope_run = points[path[-2]] - points[last], last - path[-2]
    if points[last] > 0:
        if slope_rise <= 0:
            raise ValueError("the curve does not fall at the end of the sweep")
        ramp[last - (-points[last] * slope_run // slope_rise)] = 0
    return ramp


def value_at(ramp: dict[int, int], offset: float) -> float:
    """The ramp in milli at any offset in dB."""
    knots = sorted(ramp)
    for a, b in pairwise(knots):
        if a <= offset <= b:
            return ramp[a] + (ramp[b] - ramp[a]) * (offset - a) / (b - a)
    return 0.0


def largest_error(ramp: dict[int, int], curve: list[float]) -> float:
    return max(abs(value_at(ramp, d) - 1000 * value) for d, value in enumerate(curve))


def table_text() -> str:
    """The YAML table for ``src/``; the same text on every platform."""
    lines = [
        "# Loss of airtime caused by a signal below a detection threshold.",
        "# GENERATED by benchmarks/calibrate_ramp.py --write; do not edit.",
        "#",
        "# Each ramp maps quarter-dB below the threshold to thousandths of full loss.",
        "# Between entries it is linear; beyond the last entry there is no loss.",
        "",
        "calibrated: true",
        "basis: analytic 802.11ax deferral and MCS model, not measured",
        "assumptions:",
        f"  detect_at_threshold_milli: {round(1000 * BASE.detect_at_threshold)}",
        f"  level_spread_qdb: {round(4 * BASE.level_spread_db)}",
        f"  noise_figure_qdb: {round(4 * BASE.noise_figure_db)}",
        f"  wanted_signal_dbm: [{BASE.weakest_signal_dbm}, {BASE.strongest_signal_dbm}]",
    ]
    for name, threshold in (("primary", PRIMARY_DBM), ("secondary", SECONDARY_DBM)):
        lines.append(f"{name}:")
        ramp = fit(loss_curve(threshold))
        lines += [f"  {4 * offset}: {milli}" for offset, milli in sorted(ramp.items())]
    return "\n".join(lines) + "\n"


def print_fit() -> None:
    placeholder = {0: 1000, 10: 0}
    for name, threshold in (("primary", PRIMARY_DBM), ("secondary", SECONDARY_DBM)):
        curve = loss_curve(threshold)
        tail = loss_curve(threshold, up_to_db=30)
        ramp = fit(curve)
        print(f"{name} (threshold {threshold} dBm)")
        print("  dB below  defers   loss    fit  old 10 dB ramp")
        for d, value in enumerate(curve):
            print(
                f"  {d:8}  {deferral(d):6.3f}  {value:5.3f}  {value_at(ramp, d) / 1000:5.3f}"
                f"  {value_at(placeholder, d) / 1000:5.3f}"
            )
        print(f"  ramp (dB: milli): {ramp}")
        print(
            f"  largest error in milli: fit {largest_error(ramp, curve):.0f}, "
            f"old ramp {largest_error(placeholder, curve):.0f}, "
            f"fit up to 30 dB {largest_error(ramp, tail):.0f}"
        )


def print_sensitivity() -> None:
    """How far the curve moves when one assumption changes."""
    changes = {
        "base": {},
        "detects 80% at the threshold": {"detect_at_threshold": 0.8},
        "detects 99% at the threshold": {"detect_at_threshold": 0.99},
        "level spread 1 dB": {"level_spread_db": 1.0},
        "level spread 6 dB": {"level_spread_db": 6.0},
        "noise figure 4 dB": {"noise_figure_db": 4.0},
        "noise figure 10 dB": {"noise_figure_db": 10.0},
        "strong clients (-60 to -40 dBm)": {
            "weakest_signal_dbm": -60,
            "strongest_signal_dbm": -40,
        },
        "weak clients (-80 to -60 dBm)": {
            "weakest_signal_dbm": -80,
            "strongest_signal_dbm": -60,
        },
    }
    for name, threshold in (("primary", PRIMARY_DBM), ("secondary", SECONDARY_DBM)):
        ramp = fit(loss_curve(threshold))
        print(f"{name}: loss in milli at 2, 5, 10 and 15 dB; largest distance to the table")
        for label, change in changes.items():
            curve = loss_curve(threshold, replace(BASE, **change))
            values = "  ".join(f"{1000 * curve[d]:4.0f}" for d in (2, 5, 10, 15))
            print(f"  {label:34}{values}   {largest_error(ramp, curve):4.0f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Derive the interference ramp.")
    parser.add_argument("--write", action="store_true", help="update the table in src/")
    parser.add_argument("--sensitivity", action="store_true", help="vary each assumption")
    args = parser.parse_args()
    print_fit()
    if args.sensitivity:
        print_sensitivity()
    if args.write:
        TABLE.write_text(table_text(), encoding="utf-8", newline="\n")
        print(f"wrote {TABLE}")
    return 0


def _above(z: float) -> float:
    """Probability that a standard normal value exceeds ``z``."""
    return math.erfc(z / math.sqrt(2)) / 2


def _rate(snr_db: float) -> float:
    """Bits per subcarrier of the fastest MCS that works at this SNR."""
    return max((bits for dbm, bits in MCS if snr_db >= dbm + SENSITIVITY_TO_SNR_DB), default=0.0)


def _milliwatt(dbm: float) -> float:
    return 10 ** (dbm / 10)


def _decibel(milliwatt: float) -> float:
    return 10 * math.log10(milliwatt)


if __name__ == "__main__":
    sys.exit(main())
