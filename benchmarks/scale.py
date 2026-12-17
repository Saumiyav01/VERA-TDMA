"""Time each pipeline stage at scale and append the results to a CSV log.

Usage (from the project root)::

    python benchmarks/scale.py [--sizes 100 250 500] [--family dense_random] [--seed 0 1]

The stages are timed by wrapping the functions ``build_result`` calls, so this
always measures the production pipeline rather than a copy of it. Notes:

* ``coord_s`` is loading and validating the topology from a JSON file;
* ``verify_s`` is the baseline and the final verification; verifier calls made
  inside class elimination or Kempe refinement count towards those stages;
* ``total_s`` also includes the lower bound, hashing and the slot matrix, so it
  is slightly more than the sum of the stages.
"""

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from run_benchmarks import FAMILIES

from vera_tdma import cli

LOG = ROOT / "benchmarks" / "log.csv"

# CSV column -> name of the stage function in ``vera_tdma.cli``.
STAGES = {
    "coord_s": "load_cli_coordinates",
    "comm_s": "build_communication_graph",
    "conflict_s": "build_conflict_graph",
    "dsatur_s": "dsatur_color",
    "class_elim_s": "eliminate_classes",
    "kempe_s": "kempe_refine",
    "verify_s": "verify_schedule",
}
FIELDS = [
    "commit", "timestamp_utc", "family", "N", "seed",
    *STAGES, "total_s", "K", "lower_bound",
]  # fmt: skip


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def current_commit():
    """Short HEAD hash, marked ``-dirty`` if the measured code in src/ differs."""
    dirty = _git("status", "--porcelain", "--", "src")
    return _git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def _timed(function, column, seconds):
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            seconds[column] += perf_counter() - start

    return wrapper


def measure(family, n, seed):
    """Run the full pipeline once and return its CSV row."""
    nodes = FAMILIES[family](n, random.Random(f"{family}-{n}-{seed}"))
    seconds = defaultdict(float)
    wrappers = {
        name: _timed(getattr(cli, name), column, seconds)
        for column, name in STAGES.items()
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "nodes.json"
        path.write_text(
            json.dumps({node.node_id: [node.x_m, node.y_m] for node in nodes}),
            encoding="utf-8",
        )
        with mock.patch.multiple(cli, **wrappers):
            start = perf_counter()
            result = cli.build_result(cli.load_cli_coordinates(path))
            total = perf_counter() - start

    if result["publication"]["status"] != cli.PUBLISHED:
        raise SystemExit(
            f"{family} N={n} seed={seed}: {result['publication']['detail']}"
        )
    return {
        "commit": current_commit(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "family": family,
        "N": n,
        "seed": seed,
        **{column: f"{seconds[column]:.4f}" for column in STAGES},
        "total_s": f"{total:.4f}",
        "K": result["metrics"]["optimized_frame_length"],
        "lower_bound": result["metrics"]["lower_bound"],
    }


def append_row(row, log=LOG):
    is_new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 250, 500])
    parser.add_argument("--family", choices=sorted(FAMILIES), default="dense_random")
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    for n in args.sizes:
        for seed in args.seed:
            row = measure(args.family, n, seed)
            append_row(row)
            print(", ".join(f"{key}={value}" for key, value in row.items()), flush=True)


if __name__ == "__main__":
    main()
