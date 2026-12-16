"""CP-SAT backend: agreement, proofs on known gap instances, honest statuses."""

import json
import random
import sys
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from vera_tdma.bounds import frame_length_lower_bound
from vera_tdma.cli import build_result, main
from vera_tdma.config import AppConfig, ConfigError
from vera_tdma.core.indexed_graph import IndexedGraph
from vera_tdma.optimization import cpsat_solver
from vera_tdma.optimization.cpsat_solver import CpsatUnavailableError, solve_cpsat
from vera_tdma.optimization.exact_solver import solve_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import run_benchmarks

HAS_ORTOOLS = cpsat_solver.cpsat_available()
CPSAT = AppConfig.from_mapping({"exact_solver": {"backend": "cpsat"}})
WITHOUT_ORTOOLS = {"ortools.sat.python": None}  # makes the import fail


def random_graph(rng, max_nodes=16):
    names = [f"N{i}" for i in range(rng.randint(1, max_nodes))]
    density = rng.random()
    return names, [pair for pair in combinations(names, 2) if rng.random() < density]


def dense_random(n, seed):
    nodes = run_benchmarks.dense_random(n, random.Random(f"dense_random-{n}-{seed}"))
    communication = run_benchmarks.build_communication_graph(nodes)
    conflict = run_benchmarks.build_conflict_graph(communication)
    return nodes, conflict, frame_length_lower_bound(conflict, communication)


@unittest.skipUnless(HAS_ORTOOLS, "needs the cpsat extra")
class CpsatSolverTests(unittest.TestCase):
    def assert_valid(self, conflict, result):
        self.assertEqual(set(result.coloring), set(conflict.nodes))
        self.assertEqual(set(result.coloring.values()), set(range(result.slots_after)))
        for first, second in conflict.edges:
            self.assertNotEqual(result.coloring[first], result.coloring[second])

    def test_agrees_with_backtracking_up_to_16_nodes(self):
        rng = random.Random(11)
        for case in range(120):
            names, edges = random_graph(rng)
            graph = run_benchmarks.nx.Graph(edges)
            graph.add_nodes_from(names)
            expected = solve_exact(graph)
            # Start from one slot per node so that CP-SAT has real work to do.
            worst = {name: i for i, name in enumerate(names)}
            for start in (None, worst):
                with self.subTest(case=case, n=len(names), worst_start=start is not None):
                    result = solve_cpsat(graph, coloring=start)
                    self.assertTrue(result.is_optimal)
                    self.assertEqual(result.slots_after, expected.chromatic_number)
                    self.assertEqual(result.proven_lower_bound, expected.chromatic_number)
                    self.assert_valid(graph, result)

    def test_closes_known_gaps_in_under_ten_seconds(self):
        for n, heuristic, bound in ((100, 19, 18), (500, 25, 24)):
            with self.subTest(n=n):
                nodes, conflict, lower_bound = dense_random(n, 0)
                published = build_result(nodes)["node_to_slot"]
                self.assertEqual(len(set(published.values())), heuristic)
                self.assertEqual(lower_bound, bound)
                result = solve_cpsat(
                    conflict, coloring=published, lower_bound=lower_bound, time_limit_seconds=10
                )
                self.assertEqual(result.status, "OPTIMAL")
                self.assertEqual((result.slots_before, result.slots_after), (heuristic, bound))
                self.assertEqual(result.gap, 0)
                self.assertLess(result.runtime_seconds, 10)
                self.assert_valid(conflict, result)

    def test_proves_the_heuristic_optimal_when_the_bound_is_weak(self):
        # A 5-cycle has no triangle but needs three colors.
        names = list("ABCDE")
        graph = IndexedGraph.from_edges(names, zip(names, names[1:] + names[:1], strict=True))
        result = solve_cpsat(graph)
        self.assertEqual(result.status, "OPTIMAL")
        self.assertEqual((result.slots_before, result.slots_after), (3, 3))
        self.assertEqual(result.proven_lower_bound, 3)

    def test_clique_cover_contains_exactly_the_conflict_edges(self):
        rng = random.Random(12)
        for _ in range(50):
            graph = IndexedGraph.from_edges(*random_graph(rng, 25))
            covered = {
                pair for clique in cpsat_solver._clique_cover(graph) for pair in combinations(clique, 2)
            }
            edges = {(v, u) for v, adjacent in enumerate(graph.adjacency) for u in adjacent if v < u}
            self.assertEqual(covered, edges)

    def test_deterministic_runs_repeat_and_use_one_seeded_worker(self):
        _, conflict, _ = dense_random(100, 0)
        first, second = solve_cpsat(conflict), solve_cpsat(conflict)
        self.assertEqual(first.coloring, second.coloring)
        self.assertEqual(first.branches, second.branches)

        cp_model = cpsat_solver._load_cp_model()
        seen = []
        original = cp_model.CpSolver.Solve

        def record(solver, model):
            seen.append((solver.parameters.num_search_workers, solver.parameters.random_seed))
            return original(solver, model)

        with patch.object(cp_model.CpSolver, "Solve", record):
            solve_cpsat(conflict, random_seed=7)
            solve_cpsat(conflict, random_seed=7, deterministic=False)
        self.assertEqual(seen[0], (1, 7))
        self.assertEqual(seen[-1], (0, 7))  # 0 lets CP-SAT use every core

    def test_running_out_of_time_never_claims_optimality(self):
        _, conflict, bound = dense_random(100, 0)
        stopped = solve_cpsat(conflict, lower_bound=bound, time_limit_seconds=1e-9)
        self.assertEqual(stopped.status, "BUDGET_STOP")
        self.assertFalse(stopped.is_optimal)
        self.assertEqual(stopped.slots_after, stopped.slots_before)
        self.assertEqual(stopped.gap, stopped.slots_after - bound)
        self.assertGreater(stopped.gap, 0)

    def test_improving_before_running_out_of_time_is_feasible_not_optimal(self):
        names = list("ABCDE")
        graph = IndexedGraph.from_edges(names, zip(names, names[1:] + names[:1], strict=True))
        cp_model = cpsat_solver._load_cp_model()
        original = cp_model.CpSolver.Solve
        calls = []

        def stop_after_first(solver, model):
            calls.append(1)
            return original(solver, model) if len(calls) == 1 else cp_model.UNKNOWN

        with patch.object(cp_model.CpSolver, "Solve", stop_after_first):
            result = solve_cpsat(graph, coloring={name: i for i, name in enumerate(names)})
        self.assertEqual(result.status, "FEASIBLE")
        self.assertFalse(result.is_optimal)
        self.assertLess(result.slots_after, 5)
        self.assertEqual(result.proven_lower_bound, 2)

    def test_invalid_arguments_and_empty_graph(self):
        graph = IndexedGraph.from_edges(["A", "B"], [("A", "B")])
        with self.assertRaisesRegex(ValueError, "time_limit_seconds"):
            solve_cpsat(graph, time_limit_seconds=0)
        with self.assertRaisesRegex(ValueError, "invalid"):
            solve_cpsat(graph, coloring={"A": 0, "B": 0})
        with self.assertRaisesRegex(ValueError, "lower_bound"):
            solve_cpsat(graph, lower_bound=3)
        empty = solve_cpsat(IndexedGraph.from_edges([], []))
        self.assertEqual((empty.status, empty.slots_after), ("OPTIMAL", 0))

    def test_pipeline_reports_the_proof_without_changing_the_schedule(self):
        nodes, _, _ = dense_random(100, 0)
        plain = build_result(nodes)
        result = build_result(nodes, run_exact=True, config=CPSAT)
        exact = result["exact_solver"]
        self.assertEqual((exact["backend"], exact["status"]), ("cpsat", "EXACT"))
        self.assertEqual(exact["solver_status"], "OPTIMAL")
        self.assertEqual((exact["chromatic_number"], exact["optimality_gap"]), (18, 1))
        self.assertEqual(result["schedule_hash"], plain["schedule_hash"])
        self.assertIsNone(plain["manifest"]["ortools_version"])
        self.assertEqual(
            result["manifest"]["ortools_version"], solve_cpsat(IndexedGraph.from_edges([], [])).ortools_version
        )

    def test_pipeline_reports_bounds_when_the_budget_runs_out(self):
        nodes, _, _ = dense_random(100, 0)
        config = AppConfig.from_mapping(
            {"exact_solver": {"backend": "cpsat", "timeout_seconds": 1e-9}}
        )
        exact = build_result(nodes, run_exact=True, config=config)["exact_solver"]
        self.assertEqual((exact["status"], exact["solver_status"]), ("BOUNDED", "BUDGET_STOP"))
        self.assertIsNone(exact["chromatic_number"])
        self.assertIsNone(exact["optimality_gap"])
        self.assertEqual((exact["lower_bound"], exact["upper_bound"]), (18, 19))


class BackendSelectionTests(unittest.TestCase):
    NODES = tuple(run_benchmarks.Node(f"N{i}", 300.0 * i, 0.0) for i in range(4))

    def run_cli(self, *args):
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "in.json"), Path(folder, "out.json")
            source.write_text(json.dumps({n.node_id: [n.x_m, n.y_m] for n in self.NODES}))
            errors = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                code = main(["--input", str(source), "--output", str(target), *args])
            self.assertEqual(code, 0, errors.getvalue())
            return json.loads(target.read_text(encoding="utf-8")), errors.getvalue()

    def test_backtrack_is_the_default(self):
        result, errors = self.run_cli()
        self.assertEqual(result["exact_solver"]["backend"], "backtrack")
        self.assertEqual(errors, "")

    @unittest.skipUnless(HAS_ORTOOLS, "needs the cpsat extra")
    def test_flag_selects_cpsat_and_its_node_limit(self):
        result, errors = self.run_cli("--exact-backend", "cpsat")
        exact = result["exact_solver"]
        self.assertEqual((exact["backend"], exact["chromatic_number"]), ("cpsat", 3))
        self.assertEqual(exact["max_nodes"], 1000)
        self.assertEqual(result["manifest"]["config"]["exact_solver"]["backend"], "cpsat")
        self.assertEqual(errors, "")
        limited, _ = self.run_cli("--exact-backend", "cpsat", "--exact-max-nodes", "2")
        self.assertEqual(limited["exact_solver"]["status"], "BOUNDED/SKIPPED")
        self.assertIsNone(limited["manifest"]["ortools_version"])

    def test_missing_ortools_falls_back_with_a_warning(self):
        with patch.dict(sys.modules, WITHOUT_ORTOOLS):
            result, errors = self.run_cli(
                "--exact-backend", "cpsat", "--exact-max-nodes", "900"
            )
        exact = result["exact_solver"]
        self.assertEqual((exact["backend"], exact["requested_backend"]), ("backtrack", "cpsat"))
        self.assertEqual((exact["status"], exact["chromatic_number"]), ("EXACT", 3))
        self.assertEqual(exact["max_nodes"], 16)
        self.assertIn("OR-Tools is not installed", errors)
        # The manifest records what ran, not what was asked for.
        self.assertEqual(result["manifest"]["config"]["exact_solver"]["backend"], "backtrack")
        self.assertIsNone(result["manifest"]["ortools_version"])

    def test_missing_ortools_is_a_clear_import_error(self):
        with patch.dict(sys.modules, WITHOUT_ORTOOLS):
            self.assertFalse(cpsat_solver.cpsat_available())
            with self.assertRaisesRegex(CpsatUnavailableError, r"vera-tdma\[cpsat\]"):
                solve_cpsat(IndexedGraph.from_edges(["A"], []))
        self.assertTrue(issubclass(CpsatUnavailableError, ImportError))

    def test_configuration_is_validated(self):
        for values in ({"backend": "gurobi"}, {"backend": None}, {"cpsat_max_nodes": 0}):
            with self.subTest(values=values), self.assertRaises(ConfigError):
                AppConfig.from_mapping({"exact_solver": values})


if __name__ == "__main__":
    unittest.main()
