"""The pipeline must reproduce the frozen v0 baseline exactly."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from generate_baseline import FIXTURE, baseline_cases, compute_records

CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def test_fixture_covers_300_distinct_topologies():
    assert len(CASES) == 300
    assert len({case["input_hash"] for case in CASES}) == 300
    assert [(c["family"], c["n"], c["seed"]) for c in CASES] == baseline_cases()


def test_pipeline_reproduces_baseline():
    actual = compute_records((c["family"], c["n"], c["seed"]) for c in CASES)
    mismatches = [
        f"{want['family']} n={want['n']} seed={want['seed']} {key}: "
        f"expected {want[key]}, got {got[key]}"
        for want, got in zip(CASES, actual, strict=True)
        for key in ("input_hash", "schedule_hash", "K", "frame_length_lower_bound")
        if want[key] != got[key]
    ]
    assert not mismatches, f"{len(mismatches)} mismatches:\n" + "\n".join(mismatches)
