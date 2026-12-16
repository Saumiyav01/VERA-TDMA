import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vera_tdma.cli import build_result, format_report, main
from vera_tdma.coordinates import Node
from vera_tdma.core.gate import (
    PUBLISHED,
    PUBLISHED_BASELINE,
    TRIPWIRE_EXIT_CODE,
    WITHHELD,
    gate_baseline,
    gate_candidate,
)
from vera_tdma.verification import ScheduleViolation, VerificationResult

PASS = VerificationResult(3, 3, 0, (), True)
FAIL = VerificationResult(
    3, 3, 0, (ScheduleViolation("A", "B", 0, 0, "direct", message="stub"),), True
)
GOOD = {"A": 0, "B": 1, "C": 2}
TOO_SHORT = {"A": 0, "B": 1, "C": 0}
TRIANGLE = [Node("A", 0, 0), Node("B", 100, 0), Node("C", 50, 80)]  # needs 3 slots


def always_pass(*_args, **_kwargs):
    return PASS


class GateTests(unittest.TestCase):
    def test_baseline_outcomes(self):
        self.assertEqual(gate_baseline(GOOD, None, 3).status, WITHHELD)
        self.assertEqual(gate_baseline(GOOD, FAIL, 3).status, WITHHELD)
        self.assertEqual(gate_baseline(GOOD, PASS, 3).status, PUBLISHED_BASELINE)

    def test_candidate_outcomes(self):
        baseline = gate_baseline(GOOD, PASS, 3)
        self.assertEqual(gate_candidate(baseline, GOOD, PASS, 3).status, PUBLISHED)
        self.assertIs(gate_candidate(baseline, GOOD, FAIL, 3), baseline)
        self.assertIs(gate_candidate(baseline, GOOD, None, 3), baseline)

    def test_verified_schedule_below_the_bound_is_withheld(self):
        for decision in (
            gate_baseline(TOO_SHORT, PASS, 3),
            gate_candidate(gate_baseline(GOOD, PASS, 3), TOO_SHORT, PASS, 3),
        ):
            self.assertEqual(decision.status, WITHHELD)
            self.assertIsNotNone(decision.tripwire)
            self.assertIsNone(decision.coloring)

    def test_rejected_schedule_below_the_bound_is_an_ordinary_fallback(self):
        decision = gate_candidate(gate_baseline(GOOD, PASS, 3), TOO_SHORT, FAIL, 3)
        self.assertEqual(decision.status, PUBLISHED_BASELINE)
        self.assertIsNone(decision.tripwire)


class TripwirePipelineTests(unittest.TestCase):
    def assert_tripped(self, result):
        self.assertEqual(result["publication"]["status"], WITHHELD)
        self.assertIsNotNone(result["publication"]["tripwire"])
        self.assertEqual(result["node_to_slot"], {})
        self.assertEqual(result["slot_matrix"]["rows"], {})
        self.assertIsNone(result["schedule_hash"])
        self.assertIsNone(result["metrics"]["optimized_frame_length"])
        self.assertIsNone(result["exact_solver"]["optimality_gap"])
        report = format_report(result)
        self.assertIn("TRIPWIRE", report)
        self.assertIn("SCHEDULE WITHHELD", report)
        self.assertNotIn("verified conflict-free", report)

    def test_stub_verifier_accepting_a_short_optimized_schedule(self):
        with (
            patch("vera_tdma.cli.verify_schedule", side_effect=always_pass),
            patch(
                "vera_tdma.cli.eliminate_classes",
                return_value=SimpleNamespace(
                    coloring=TOO_SHORT,
                    attempted_eliminations=1,
                    successful_eliminations=1,
                    budget_exhausted=False,
                ),
            ),
            patch(
                "vera_tdma.cli.kempe_refine",
                return_value=SimpleNamespace(
                    coloring=TOO_SHORT,
                    attempted_swaps=0,
                    trivial_swaps=0,
                    nontrivial_swaps=0,
                    accepted_improvements=0,
                    budget_exhausted=False,
                ),
            ),
        ):
            self.assert_tripped(build_result(TRIANGLE))

    def test_stub_verifier_accepting_a_short_baseline(self):
        with (
            patch("vera_tdma.cli.verify_schedule", side_effect=always_pass),
            patch("vera_tdma.cli.dsatur_color", return_value=(TOO_SHORT, 2)),
        ):
            self.assert_tripped(build_result(TRIANGLE))

    def test_bound_proven_by_the_exact_search_also_trips(self):
        with (
            patch("vera_tdma.cli.frame_length_lower_bound", return_value=1),
            patch("vera_tdma.cli.verify_schedule", side_effect=always_pass),
            patch("vera_tdma.cli.dsatur_color", return_value=(TOO_SHORT, 2)),
            patch("vera_tdma.cli.eliminate_classes", side_effect=RuntimeError("stub")),
        ):
            self.assert_tripped(build_result(TRIANGLE, run_exact=True))

    def test_exit_code_is_distinct_and_cannot_be_silenced(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "nodes.json"
            source.write_text(
                json.dumps({n.node_id: [n.x_m, n.y_m] for n in TRIANGLE}), encoding="utf-8"
            )
            config = Path(folder) / "config.yaml"
            config.write_text(
                "validation: {fail_on_verification_error: false, run_golden_tests: false}\n",
                encoding="utf-8",
            )
            output = Path(folder) / "out.json"
            with (
                patch("vera_tdma.cli.verify_schedule", side_effect=always_pass),
                patch("vera_tdma.cli.dsatur_color", return_value=(TOO_SHORT, 2)),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = main(
                    ["--input", str(source), "--config", str(config), "--output", str(output)]
                )
            self.assertEqual(code, TRIPWIRE_EXIT_CODE)
            self.assertNotIn(TRIPWIRE_EXIT_CODE, (0, 1, 2, 3))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
