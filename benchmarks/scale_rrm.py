"""Time the RRM planner on tri-band sites, with peak memory, and log to a CSV file.

    python benchmarks/scale_rrm.py [--solvers greedy tabu cpsat] [--budget-seconds 2]

Every case runs in a process of its own, so that its peak memory is its own. The
publication gate itself is measured, by wrapping the functions it calls:

* ``load_s`` is loading OR-Tools, which the budget does not cover;
* ``solver_s`` is the rest of the solver; its first stage, greedy, ignores the budget;
* ``verify_s`` is the independent verifier, on the live and on the solver's plan;
* ``total_s`` is the whole gate, including the checks of its input;
* ``peak_rss_mb`` is that of the process, ``import_rss_mb`` the part of it that was
  in use before the run (Python, NetworkX, SciPy). Both in MiB.
"""

import argparse
import csv
import ctypes
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from time import perf_counter
from unittest import mock

from generators import NOW, generate_site
from scale import ROOT, _timed, current_commit

from vera_tdma.core import gate
from vera_tdma.rrm.model import RrmWeights

LOG = ROOT / "benchmarks" / "log_rrm.csv"
SITES = (("multi_floor_office", 80), ("multi_floor_office", 100), ("auditorium", 80))
STAGES = {"load_s": "preload", "solver_s": "run_rrm_solver", "verify_s": "verify_rrm_plan"}
FIELDS = [
    "commit", "timestamp_utc", "family", "aps", "radios", "seed", "solver", "budget_s",
    *STAGES, "total_s", "import_rss_mb", "peak_rss_mb", "status", "cost_milli",
]  # fmt: skip


def peak_rss_mb():
    """The most physical memory this process has used so far."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                *((f"unused{i}", ctypes.c_size_t) for i in range(6)),
            ]

        counters = Counters(cb=ctypes.sizeof(Counters))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32,
        ]  # fmt: skip
        if not kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / 2**20
    import resource

    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return used / (2**20 if sys.platform == "darwin" else 2**10)


def measure(family, aps, seed, solver, budget):
    """Plan one site through the gate and return its CSV row."""
    site = generate_site(family, aps, seed, tri_band=True)
    seconds = defaultdict(float)
    wrappers = {
        name: _timed(getattr(gate, name), column, seconds) for column, name in STAGES.items()
    }
    before = peak_rss_mb()
    with mock.patch.multiple(gate, **wrappers):
        start = perf_counter()
        decision = gate.evaluate_rrm_publication(
            site, NOW, RrmWeights(), solver=solver, budget_seconds=budget
        )
        total = perf_counter() - start
    seconds["solver_s"] -= seconds["load_s"]  # loading happens inside the solver call
    if decision.status != gate.PUBLISHED:
        raise SystemExit(f"{family} {aps} {solver}: {decision.detail}")
    return {
        "commit": current_commit(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "family": family,
        "aps": aps,
        "radios": len(site.radios),
        "seed": seed,
        "solver": solver,
        "budget_s": budget,
        **{column: f"{seconds[column]:.4f}" for column in STAGES},
        "total_s": f"{total:.4f}",
        "import_rss_mb": f"{before:.1f}",
        "peak_rss_mb": f"{peak_rss_mb():.1f}",
        "status": decision.candidate.status,
        "cost_milli": decision.verification.cost_milli,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solvers", choices=gate.RRM_SOLVERS, nargs="+", default=gate.RRM_SOLVERS)
    parser.add_argument("--budget-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--case", nargs=2, metavar=("FAMILY", "APS"), help="run one site only")
    args = parser.parse_args()
    if args.case and len(args.solvers) == 1:
        family, aps = args.case
        row = measure(family, int(aps), args.seed, args.solvers[0], args.budget_seconds)
        is_new = not LOG.exists()
        with LOG.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        print(", ".join(f"{key}={value}" for key, value in row.items()), flush=True)
        return
    for family, aps in [args.case] if args.case else SITES:
        for solver in args.solvers:
            subprocess.run(
                [sys.executable, __file__, "--case", family, str(aps), "--solvers", solver]
                + ["--budget-seconds", str(args.budget_seconds), "--seed", str(args.seed)],
                check=True,
            )


if __name__ == "__main__":
    main()
