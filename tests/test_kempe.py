import unittest
from unittest.mock import patch

import networkx as nx

from vera_tdma.bounds import frame_length_lower_bound
from vera_tdma.cli import build_result, format_report
from vera_tdma.coordinates import Node
from vera_tdma.core.delta import BlockedNodes
from vera_tdma.core.indexed_graph import as_indexed
from vera_tdma.optimization.kempe import _swaps, kempe_refine
from vera_tdma.verification import verify_schedule


def two_disjoint_edges():
    graph = nx.Graph()
    graph.add_nodes_from(
        [
            ("A", {"x_m": 0, "y_m": 0}),
            ("B", {"x_m": 100, "y_m": 0}),
            ("C", {"x_m": 2000, "y_m": 0}),
            ("D", {"x_m": 2100, "y_m": 0}),
        ]
    )
    graph.add_edges_from([("A", "B"), ("C", "D")])
    return graph


class KempeRefinementTests(unittest.TestCase):
    def test_components_are_complete_and_ordered_by_smallest_node(self):
        graph = as_indexed(two_disjoint_edges())
        colors = [0, 1, 0, 1]  # A, B, C, D
        swaps = list(_swaps(BlockedNodes(graph, colors).neighbors_by_color, colors, [0, 1]))
        self.assertEqual(swaps, [(0, 1, {0, 1}), (0, 1, {2, 3})])

    def test_swap_that_allows_no_elimination_is_rejected(self):
        coloring = {"A": 0, "B": 1, "C": 0, "D": 1}
        with patch("vera_tdma.optimization.kempe.eliminate_indexed") as eliminate:
            result = kempe_refine(two_disjoint_edges(), coloring)
        eliminate.assert_not_called()
        self.assertEqual(result.attempted_swaps, 2)
        self.assertEqual(result.accepted_improvements, 0)
        self.assertEqual(result.coloring, coloring)

    def test_no_improvement_keeps_original_coloring_and_verifies_it(self):
        graph = two_disjoint_edges()
        coloring = {"A": 0, "B": 1, "C": 0, "D": 1}
        original = dict(coloring)
        result = kempe_refine(graph, coloring)

        self.assertEqual(coloring, original)
        self.assertEqual(result.coloring, original)
        self.assertEqual(result.slots_after, result.slots_before)
        self.assertEqual(result.accepted_improvements, 0)
        self.assertTrue(
            verify_schedule(
                [
                    Node(node, data["x_m"], data["y_m"])
                    for node, data in graph.nodes(data=True)
                ],
                result.coloring,
            ).valid
        )

    def test_repeated_execution_and_different_insertion_orders_are_deterministic(self):
        graph = two_disjoint_edges()
        reordered = nx.Graph()
        reordered.add_nodes_from(reversed(list(graph.nodes(data=True))))
        reordered.add_edges_from(reversed(list(graph.edges)))
        coloring = {"A": 0, "B": 1, "C": 0, "D": 1}

        first = kempe_refine(graph, coloring)
        second = kempe_refine(graph, coloring)
        reordered_result = kempe_refine(reordered, coloring)

        self.assertEqual(first, second)
        self.assertEqual(first.coloring, reordered_result.coloring)
        self.assertEqual(first.attempted_swaps, reordered_result.attempted_swaps)

    def test_color_pair_order_is_ascending(self):
        graph = nx.Graph()
        graph.add_nodes_from(
            (node, {"x_m": index * 10, "y_m": 0})
            for index, node in enumerate(["A", "B", "C", "D"])
        )
        nodes = list(graph.nodes)
        graph.add_edges_from(
            (first, second)
            for index, first in enumerate(nodes)
            for second in nodes[index + 1 :]
        )
        coloring = {"A": 0, "B": 1, "C": 2, "D": 3}
        graph = as_indexed(graph)
        colors = graph.colors_from(coloring)
        swaps = _swaps(BlockedNodes(graph, colors).neighbors_by_color, colors, range(4))
        self.assertEqual(
            [(first, second) for first, second, _ in swaps],
            [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        )

    def test_exits_immediately_with_zero_swaps_at_the_lower_bound(self):
        graph = two_disjoint_edges()
        coloring = {"A": 0, "B": 1, "C": 0, "D": 1}
        self.assertEqual(frame_length_lower_bound(graph), 2)
        with patch("vera_tdma.optimization.kempe._swaps") as swaps:
            result = kempe_refine(graph, coloring, lower_bound=2)
        swaps.assert_not_called()
        self.assertEqual(result.attempted_swaps, 0)
        self.assertEqual(result.trivial_swaps, 0)
        self.assertEqual(result.nontrivial_swaps, 0)
        self.assertEqual(result.coloring, coloring)
        self.assertFalse(result.budget_exhausted)

    def test_searches_when_above_the_lower_bound(self):
        result = kempe_refine(
            two_disjoint_edges(), {"A": 0, "B": 1, "C": 0, "D": 1}, lower_bound=1
        )
        self.assertEqual(result.attempted_swaps, 2)

    def test_counts_single_node_and_multi_node_swaps_separately(self):
        graph = two_disjoint_edges()
        graph.add_node("E", x_m=5000, y_m=0)
        result = kempe_refine(graph, {"A": 0, "B": 1, "C": 0, "D": 1, "E": 0})
        self.assertEqual(result.trivial_swaps, 1)
        self.assertEqual(result.nontrivial_swaps, 2)
        self.assertEqual(result.attempted_swaps, 3)

    def test_pipeline_passes_the_bound_and_reports_both_swap_counts(self):
        result = build_result([Node("A", 0, 0), Node("B", 100, 0)])
        audit = result["optimization_audit"]
        self.assertEqual(result["metrics"]["lower_bound_gap"], 0)
        self.assertEqual(audit["kempe_attempts"], 0)
        self.assertEqual(audit["kempe_trivial_swaps"], 0)
        self.assertEqual(audit["kempe_nontrivial_swaps"], 0)
        report = format_report(result)
        self.assertIn("Single-Node Swaps: 0", report)
        self.assertIn("Multi-Node Swaps: 0", report)

    def test_final_slot_count_never_exceeds_input(self):
        graph = two_disjoint_edges()
        result = kempe_refine(graph, {"A": 0, "B": 1, "C": 0, "D": 1})
        self.assertLessEqual(result.slots_after, result.slots_before)


if __name__ == "__main__":
    unittest.main()
