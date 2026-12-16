"""Freeze the pipeline's observable output on 300 distinct topologies.

Usage (from the project root)::

    python experiments/generate_baseline.py

Writes ``tests/fixtures/baseline_v0.json``, which
``tests/test_baseline_equivalence.py`` replays. Regenerate it only when a
change of schedule is intended; a refactor or speed-up must leave it alone.
"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmarks import FAMILIES

from vera_tdma.cli import build_result
from vera_tdma.coordinates import Node

FIXTURE = (
    Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "baseline_v0.json"
)

# family -> {N: number of seeds}. ``hub_spoke`` conflict graphs are complete and
# take about a minute each at N = 100, so large ones are rationed.
SEED_COUNTS = {
    "sparse_random": {16: 15, 30: 15, 60: 15, 100: 15},
    "dense_random": {16: 15, 30: 15, 60: 15, 100: 15},
    "clustered": {16: 15, 30: 15, 60: 15, 100: 15},
    "chain": {16: 15, 30: 15, 60: 15, 100: 15},
    "hub_spoke": {16: 20, 30: 17, 60: 2, 100: 1},
    # ``grid`` ignores its seed, so variety comes from the size instead.
    "grid": {n: 1 for n in (16, 36, 49, *range(20, 101, 5))},
}


def baseline_cases():
    """Return the ``(family, n, seed)`` triples in fixture order."""
    return [
        (family, n, seed)
        for family, sizes in SEED_COUNTS.items()
        for n, seeds in sorted(sizes.items())
        for seed in range(seeds)
    ]


def baseline_nodes(family, n, seed):
    """Build one topology with coordinates rounded to a micrometre.

    ``sin``, ``cos`` and ``gauss`` may differ in the last bit between platforms'
    math libraries; rounding keeps ``input_hash`` portable. Adding 0.0 turns
    -0.0 into 0.0, which would otherwise hash differently.
    """
    nodes = FAMILIES[family](n, random.Random(f"{family}-{n}-{seed}"))
    return [
        Node(node.node_id, round(node.x_m, 6) + 0.0, round(node.y_m, 6) + 0.0)
        for node in nodes
    ]


def compute_record(case):
    """Run the default pipeline (no exact solver) on one case."""
    family, n, seed = case
    result = build_result(baseline_nodes(family, n, seed))
    return {
        "family": family,
        "n": n,
        "seed": seed,
        "input_hash": result["input_hash"],
        "schedule_hash": result["schedule_hash"],
        "K": result["metrics"]["optimized_frame_length"],
        # Without the exact solver this is exactly frame_length_lower_bound(...).
        "frame_length_lower_bound": result["metrics"]["lower_bound"],
    }


def compute_records(cases):
    """Compute records in parallel, returned in the order of ``cases``."""
    cases = [tuple(case) for case in cases]
    # Slowest first, so one long case does not run alone at the end.
    by_cost = sorted(cases, key=lambda c: (c[0] == "hub_spoke", c[1]), reverse=True)
    with ProcessPoolExecutor() as pool:
        records = dict(zip(by_cost, pool.map(compute_record, by_cost)))
    return [records[case] for case in cases]


def main():
    records = compute_records(baseline_cases())
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    # One record per line keeps diffs readable.
    lines = ",\n".join("    " + json.dumps(record) for record in records)
    text = f'{{\n  "version": 0,\n  "cases": [\n{lines}\n  ]\n}}\n'
    FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(records)} cases to {FIXTURE}")


if __name__ == "__main__":
    main()
