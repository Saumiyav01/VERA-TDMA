import ast
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx

import vera_tdma
from vera_tdma import cli
from vera_tdma.cli import build_result
from vera_tdma.coordinates import Node, load_coordinates
from vera_tdma.core.delta import BlockedNodes, swap_is_valid
from vera_tdma.core.ids import IdIndex
from vera_tdma.core.indexed_graph import IndexedGraph, as_indexed
from vera_tdma.optimization.class_elimination import (
    eliminate_classes,
    eliminate_indexed,
)
from vera_tdma.optimization.kempe import _swaps, kempe_refine
from vera_tdma.scheduling.dsatur import dsatur_color

PACKAGE = Path(vera_tdma.__file__).parent


def random_graph(seed, count=14, density=0.35):
    rng = random.Random(seed)
    names = [f"N{i}" for i in range(count)]
    edges = [pair for pair in itertools.combinations(names, 2) if rng.random() < density]
    return IndexedGraph.from_edges(names, edges), rng


def random_coloring(graph, rng):
    """A valid but wasteful coloring, so that improvements exist."""
    colors = [-1] * graph.num_nodes
    for v in rng.sample(range(graph.num_nodes), graph.num_nodes):
        free = [c for c in range(graph.num_nodes + 1) if graph.is_valid_move(colors, v, c)]
        colors[v] = rng.choice(free[:3])
    renumber = {old: new for new, old in enumerate(sorted(set(colors)))}
    return [renumber[color] for color in colors]


class IdIndexTests(unittest.TestCase):
    def test_natural_order_and_reverse_map(self):
        ids = IdIndex(["Node10", "Node2", "a1", "a"])
        self.assertEqual(ids.ids, ("Node2", "Node10", "a", "a1"))
        self.assertEqual([ids.index_of(node_id) for node_id in ids.ids], [0, 1, 2, 3])
        self.assertEqual(ids.id_of(1), "Node10")
        self.assertIn("a", ids)
        self.assertNotIn("b", ids)

    def test_duplicates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            IdIndex(["A", "A"])


class InsertionOrderTests(unittest.TestCase):
    def test_json_key_order_changes_neither_the_id_map_nor_any_hash(self):
        rng = random.Random(8)
        # "N3" and "N٣" (an Arabic-Indic 3) have equal numeric values, and
        # "n7" / "n07" differ only in padding: the hardest IDs to order.
        names = ["N3", "N٣", "n7", "n07", "Node10", "Node2", "node2", "9", "x"]
        names += [f"AP-{i}" for i in range(40)]
        points = {name: [rng.uniform(0, 2500), rng.uniform(0, 2500)] for name in names}
        shuffled = list(points)
        rng.shuffle(shuffled)
        runs = []
        with tempfile.TemporaryDirectory() as folder:
            for order in (list(points), list(points)[::-1], shuffled):
                path = Path(folder) / "nodes.json"
                path.write_text(json.dumps({n: points[n] for n in order}), encoding="utf-8")
                nodes = load_coordinates(path)
                result = build_result(nodes)
                # Nodes handed over in raw key order must not matter either.
                raw = build_result([Node(n, *points[n]) for n in order])
                for item in (result, raw):
                    runs.append(
                        (
                            IdIndex(order).as_dict(),
                            item["input_hash"],
                            item["schedule_hash"],
                            item["manifest_sha256"],
                        )
                    )
        for run in runs[1:]:
            self.assertEqual(run, runs[0])


class IndexedGraphTests(unittest.TestCase):
    def test_valid_move_matches_the_definition(self):
        graph, rng = random_graph(1)
        colors = random_coloring(graph, rng)
        for v, color in itertools.product(range(graph.num_nodes), range(6)):
            changed = [*colors]
            changed[v] = color
            valid = all(changed[v] != changed[u] for u in graph.neighbors(v))
            self.assertEqual(graph.is_valid_move(colors, v, color), valid)

    def test_solvers_need_no_coordinates_and_no_networkx_attributes(self):
        bare = nx.Graph([("A", "B"), ("B", "C"), ("C", "D")])
        wasteful = {"A": 0, "B": 1, "C": 2, "D": 3}
        for graph in (bare, as_indexed(bare)):
            self.assertEqual(dsatur_color(graph)[1], 2)
            self.assertEqual(eliminate_classes(graph, wasteful).slots_after, 2)
            self.assertEqual(kempe_refine(graph, wasteful).slots_after, 2)

    def test_solver_cores_accept_any_conflict_model(self):
        class Path4:  # 0 - 1 - 2 - 3, implements only the protocol
            num_nodes = 4

            def neighbors(self, v):
                return [u for u in (v - 1, v + 1) if 0 <= u < 4]

            def is_valid_move(self, colors, v, color):
                return all(colors[u] != color for u in self.neighbors(v))

        self.assertEqual(len(set(eliminate_indexed(Path4(), [0, 1, 2, 3]).colors)), 2)

    def test_invalid_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "self-loops"):
            IndexedGraph.from_edges(["A"], [("A", "A")])
        with self.assertRaises(TypeError):
            as_indexed("not a graph")
        graph = IndexedGraph.from_edges(["A", "B"], [("A", "B")])
        for coloring in ({"A": 0}, {"A": 0, "B": 0}, {"A": 0, "B": True}, {"A": 0, "C": 1}):
            with self.subTest(coloring=coloring), self.assertRaises(ValueError):
                graph.colors_from(coloring)


class DeltaTests(unittest.TestCase):
    def test_swap_check_matches_full_validation(self):
        outcomes = set()
        for seed in range(150):
            graph, rng = random_graph(seed)
            colors = random_coloring(graph, rng)
            first, second = rng.sample(sorted(set(colors)), 2)
            nodes = [v for v, color in enumerate(colors) if color in (first, second)]
            # Arbitrary subsets, not only true Kempe components.
            chosen = set(rng.sample(nodes, rng.randint(1, len(nodes))))
            swapped = [
                (second if color == first else first) if v in chosen else color
                for v, color in enumerate(colors)
            ]
            expected = all(
                swapped[v] != swapped[u] for v in range(len(colors)) for u in graph.neighbors(v)
            )
            self.assertEqual(swap_is_valid(graph, colors, chosen, first, second), expected)
            outcomes.add(expected)
        self.assertEqual(outcomes, {True, False})

    def test_filter_never_hides_a_swap_that_would_help(self):
        helped = filtered = 0
        for seed in range(150):
            graph, rng = random_graph(seed)
            colors = eliminate_indexed(graph, random_coloring(graph, rng)).colors
            blocked = BlockedNodes(graph, colors)
            slots = sorted(set(colors))
            for first, second, component in _swaps(blocked.neighbors_by_color, colors, slots):
                swapped = [
                    (second if color == first else first) if v in component else color
                    for v, color in enumerate(colors)
                ]
                self.assertTrue(swap_is_valid(graph, colors, component, first, second))
                helps = len(set(eliminate_indexed(graph, swapped).colors)) < len(slots)
                if blocked.swap_may_help(component, first, second):
                    helped += helps
                else:
                    self.assertFalse(helps)
                    filtered += 1
        self.assertGreater(helped, 0)
        self.assertGreater(filtered, 0)


class ArchitectureTests(unittest.TestCase):
    def imports_of(self, path):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                yield "." * node.level + (node.module or "")
            elif isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)

    def test_solvers_import_neither_coordinates_nor_the_verifier(self):
        files = [
            PACKAGE / "scheduling" / "dsatur.py",
            PACKAGE / "optimization" / "class_elimination.py",
            PACKAGE / "optimization" / "kempe.py",
            PACKAGE / "core" / "indexed_graph.py",
            PACKAGE / "core" / "delta.py",
        ]
        for path in files:
            for name in self.imports_of(path):
                self.assertNotRegex(name, "verification|coordinates|geometry|node$|loaders")

    def test_verifier_imports_no_solver(self):
        for name in self.imports_of(PACKAGE / "verification.py"):
            self.assertNotRegex(name, "optimization|scheduling|conflict_graph|geometry|delta")

    def test_pipeline_verifies_once_per_gate_decision(self):
        rng = random.Random(4)
        nodes = [Node(f"N{i}", rng.uniform(0, 1300), rng.uniform(0, 1300)) for i in range(20)]
        with patch("vera_tdma.cli.verify_schedule", wraps=cli.verify_schedule) as verify:
            result = build_result(nodes)
        self.assertGreater(result["optimization_audit"]["kempe_attempts"], 1)
        self.assertEqual(verify.call_count, 2)  # the baseline, then the candidate


if __name__ == "__main__":
    unittest.main()
