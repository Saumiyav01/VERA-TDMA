import math
import random
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from vera_tdma.cli import build_result
from vera_tdma.communication_graph import build_communication_graph, within_range
from vera_tdma.config import AppConfig
from vera_tdma.conflict_graph import build_conflict_graph
from vera_tdma.coordinates import Node, load_coordinates, make_node
from vera_tdma.optimization.class_elimination import eliminate_classes
from vera_tdma.optimization.kempe import kempe_refine
from vera_tdma.scheduling.dsatur import dsatur_color
from vera_tdma.verification import verify_schedule


class BoundaryPolicyTests(unittest.TestCase):
    def test_reported_fractional_case_is_consistent_between_graph_and_verifier(self):
        a = Node("A", 0.0, 0.0)
        b = Node("B", 467.17233131436933, 178.1853328820786)
        linked = build_communication_graph([a, b]).number_of_edges() == 1
        verifier_conflict = not verify_schedule([a, b], {"A": 0, "B": 0}).valid
        self.assertEqual(linked, verifier_conflict)
        self.assertTrue(verify_schedule([a, b], {"A": 0, "B": 1}).valid)

    def test_graph_and_verifier_agree_on_random_boundary_cases(self):
        rng = random.Random(1)
        origin = Node("A", 0.0, 0.0)
        for _ in range(3000):
            angle = rng.random() * 2 * math.pi
            radius = 500 * (1 + rng.choice([-1, 1]) * rng.choice([0, 1e-16, 1e-15, 1e-12, 1e-9]))
            other = Node("B", radius * math.cos(angle), radius * math.sin(angle))
            linked = build_communication_graph([origin, other]).number_of_edges() == 1
            conflict = not verify_schedule([origin, other], {"A": 0, "B": 0}).valid
            self.assertEqual(linked, conflict, other)

    def test_exact_500_is_inclusive_and_strict_flag_excludes_it(self):
        a, b = Node("A", 0, 0), Node("B", 300, 400)
        self.assertEqual(build_communication_graph([a, b]).number_of_edges(), 1)
        self.assertEqual(build_communication_graph([a, b], inclusive=False).number_of_edges(), 0)
        self.assertFalse(verify_schedule([a, b], {"A": 0, "B": 0}).valid)
        self.assertTrue(verify_schedule([a, b], {"A": 0, "B": 0}, inclusive_range=False).valid)

    def test_within_range_uses_exact_arithmetic_just_outside_the_range(self):
        a = Node("A", 0.0, 0.0)
        self.assertTrue(within_range(a, Node("B", 500.0, 0.0), 500.0))
        self.assertFalse(within_range(a, Node("B", math.nextafter(500.0, 600.0), 0.0), 500.0))
        self.assertTrue(within_range(a, Node("B", math.nextafter(500.0, 0.0), 0.0), 500.0))

    def test_huge_coordinates_do_not_overflow(self):
        a, b = Node("A", 1e200, 0.0), Node("B", -1e200, 0.0)
        self.assertFalse(within_range(a, b, 500.0))
        self.assertEqual(build_communication_graph([a, b]).number_of_edges(), 0)

    def test_non_default_range_flows_through_every_stage(self):
        nodes = [Node("A", 0, 0), Node("B", 200, 0), Node("C", 400, 0), Node("D", 600, 0)]
        graph = build_communication_graph(nodes, 250.0)
        conflict = build_conflict_graph(graph)
        coloring, _ = dsatur_color(conflict)
        # These used to raise "initial coloring failed verification" because the
        # optimizers always verified with the default 500 m range.
        eliminated = eliminate_classes(conflict, coloring)
        refined = kempe_refine(conflict, eliminated.coloring)
        self.assertTrue(refined.final_verification.valid)
        self.assertTrue(verify_schedule(nodes, refined.coloring, 250.0).valid)

    def test_explicit_range_overrides_graph_metadata(self):
        nodes = [Node("A", 0, 0), Node("B", 200, 0)]
        conflict = build_conflict_graph(build_communication_graph(nodes, 250.0))
        coloring, _ = dsatur_color(conflict)
        result = eliminate_classes(conflict, coloring, communication_range_m=250.0)
        self.assertTrue(result.final_verification.valid)

    def linked_by_scheduler_and_verifier(self, nodes, inclusive, range_m=500.0):
        linked = build_communication_graph(nodes, range_m, inclusive).number_of_edges() == 1
        shared_slot = dict.fromkeys((node.node_id for node in nodes), 0)
        conflict = not verify_schedule(nodes, shared_slot, range_m, inclusive).valid
        self.assertEqual(linked, conflict)
        return linked

    def test_decimal_input_exactly_500_m_apart_follows_the_range_policy(self):
        # The binary values of 300.1 and 0.1 are slightly more than 300 apart, which
        # used to make this pair out of range.
        self.assertGreater(Fraction(300.1) - Fraction(0.1), 300)
        files = {
            "nodes.json": '{"A": [0.1, 0], "B": {"x": 300.1, "y": 400}}',
            "nodes.csv": "node_id,x_coordinate,y_coordinate\nA,0.1,0\nB,300.1,400\n",
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, text in files.items():
                path = Path(folder) / name
                path.write_text(text, encoding="utf-8")
                nodes = load_coordinates(path)
                with self.subTest(source=name):
                    self.assertTrue(self.linked_by_scheduler_and_verifier(nodes, True))
                    self.assertFalse(self.linked_by_scheduler_and_verifier(nodes, False))
        nodes = [Node("A", 0.1, 0), Node("B", 300.1, 400)]
        self.assertTrue(self.linked_by_scheduler_and_verifier(nodes, True))
        self.assertFalse(self.linked_by_scheduler_and_verifier(nodes, False))

    def test_decimal_boundary_case_flows_through_the_whole_pipeline(self):
        nodes = [Node("A", 0.1, 0), Node("B", 300.1, 400)]
        for inclusive, slots in ((True, 2), (False, 1)):
            config = AppConfig.from_mapping({"network": {"inclusive_range": inclusive}})
            result = build_result(nodes, config=config)
            self.assertEqual(result["publication"]["status"], "PUBLISHED")
            self.assertEqual(result["metrics"]["optimized_frame_length"], slots)

    def test_shifted_exact_500_m_pairs_are_always_on_the_boundary(self):
        rng = random.Random(5)
        for _ in range(500):
            x, y = (Decimal(rng.randint(-(10**9), 10**9)).scaleb(-4) for _ in range(2))
            nodes = [
                make_node("A", [x, y]),
                make_node("B", [x + Decimal(300), y - Decimal(400)]),
            ]
            self.assertTrue(self.linked_by_scheduler_and_verifier(nodes, True))
            self.assertFalse(self.linked_by_scheduler_and_verifier(nodes, False))

    def test_digits_beyond_float_precision_decide_the_range(self):
        # Both x values are the same float, 500.0.
        for text, linked in (("500." + "0" * 25 + "1", False), ("499." + "9" * 25, True)):
            nodes = [make_node("A", [0, 0]), make_node("B", [Decimal(text), 0])]
            self.assertEqual(nodes[1].x_m, 500.0)
            self.assertIs(self.linked_by_scheduler_and_verifier(nodes, True), linked)

    def test_optimizers_keep_digits_beyond_float_precision(self):
        nodes = [
            make_node("A", [0, 0]),
            make_node("B", [Decimal("500." + "0" * 25 + "1"), 0]),
        ]
        result = build_result(nodes)
        self.assertEqual(result["publication"]["status"], "PUBLISHED")
        self.assertEqual(result["metrics"]["optimized_frame_length"], 1)

    def test_decimal_range_is_not_rounded_either(self):
        nodes = [Node("A", 0.1, 0), Node("B", 0.4, 0)]
        self.assertTrue(self.linked_by_scheduler_and_verifier(nodes, True, 0.3))
        self.assertFalse(self.linked_by_scheduler_and_verifier(nodes, False, 0.3))

    def test_candidate_filter_keeps_links_between_huge_coordinates(self):
        # Floats near 1e18 are 128 m apart, so the float distance is badly wrong.
        base = 10**18 + 1
        nodes = [make_node("A", [base, 0]), make_node("B", [base + 500, 0])]
        self.assertGreater(nodes[1].x_m - nodes[0].x_m, 500.001)
        self.assertTrue(self.linked_by_scheduler_and_verifier(nodes, True))
        self.assertTrue(build_result(nodes)["verification"]["valid"])


if __name__ == "__main__":
    unittest.main()
