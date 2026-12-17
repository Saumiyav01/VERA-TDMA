"""Five technical invariants, each tested where an error would go unnoticed."""

import json
import os
import random
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import pytest
import yaml

from vera_tdma.cli import build_result
from vera_tdma.communication_graph import build_communication_graph
from vera_tdma.config import ConfigError, load_config
from vera_tdma.conflict_graph import build_conflict_graph
from vera_tdma.coordinates import Node, load_coordinates, make_node
from vera_tdma.core.gate import evaluate_rrm_publication
from vera_tdma.core.manifest import build_rrm_manifest, canonical_sha256
from vera_tdma.io.loaders import load_isolation_file, load_site_plan
from vera_tdma.optimization import exact_solver, kempe
from vera_tdma.rrm.channels import (
    allowed_options,
    load_channel_table,
    load_isolation_table,
)
from vera_tdma.rrm.interference import DEFAULT_PATH_LOSS
from vera_tdma.rrm.model import AfcGrant, Radio, RrmWeights, SitePlan
from vera_tdma.rrm.solvers import heuristic
from vera_tdma.rrm.solvers.heuristic import solve_heuristic
from vera_tdma.rrm.solvers.problem import RrmProblem
from vera_tdma.scheduling.dsatur import dsatur_color
from vera_tdma.tdma.geometry import within_range
from vera_tdma.verify.geometry_exact import derive_geometry
from vera_tdma.verify.rrm_verifier import verify_rrm_plan
from vera_tdma.verify.tdma_verifier import verify_schedule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
TICK = timedelta(microseconds=1)
WEIGHTS = RrmWeights()


# --- 1. Scheduler and verifier agree on the range boundary ----------------


def in_range(first, second, range_m, inclusive):
    """The answer of the scheduler's and of the verifier's code, which must be equal."""
    scheduler = within_range(first, second, range_m, inclusive)
    positions = [
        (node.x_exact.as_integer_ratio(), node.y_exact.as_integer_ratio())
        for node in (first, second)
    ]
    limit = Fraction(Decimal(repr(range_m))).as_integer_ratio()
    verifier = bool(derive_geometry(positions, limit, inclusive).links)
    assert scheduler is verifier
    return scheduler


@pytest.mark.parametrize("epsilon", ["1e-300", "1e-30", "1e-13", "1e-9", "0.001"])
@pytest.mark.parametrize("axis", [0, 1])
def test_boundary_policy_is_identical_in_scheduler_and_verifier(epsilon, axis):
    """(0.1, 0) and (300.1, 400) are exactly 500 m apart, though not in binary."""
    start, end = make_node("A", [Decimal("0.1"), 0]), [Decimal("300.1"), Decimal(400)]

    def moved(change):
        # Tuples, not arithmetic contexts: 1e-300 must not be rounded away.
        exact = [Fraction(value) for value in end]
        exact[axis] += change
        return Node("B", float(exact[0]), float(exact[1]), *exact)

    step = Fraction(Decimal(epsilon))
    for inclusive in (True, False):
        assert in_range(start, moved(-step), 500.0, inclusive) is True
        assert in_range(start, moved(0), 500.0, inclusive) is inclusive
        assert in_range(start, moved(step), 500.0, inclusive) is False
        assert in_range(moved(0), start, 500.0, inclusive) is inclusive
        # The same three cases with the range moved instead of the node.
        assert in_range(start, moved(0), 500.0000000001, inclusive) is True
        assert in_range(start, moved(0), 499.9999999999, inclusive) is False


# --- 2. Three-way comparison of conflict graphs ---------------------------


@pytest.mark.parametrize("seed", range(5))
def test_conflict_graphs_agree_whatever_the_insertion_order(seed):
    rng = random.Random(seed)
    # N2 and N10 sort differently as text and as numbers.
    nodes = [Node(f"N{i}", rng.uniform(0, 1800), rng.uniform(0, 1800)) for i in range(1, 31)]
    communication = build_communication_graph(nodes)
    scheduler = build_conflict_graph(communication)
    colors, _ = dsatur_color(scheduler)

    names = list(communication.nodes)
    edges = [edge[:: rng.choice((1, -1))] for edge in communication.edges]
    rng.shuffle(names)
    rng.shuffle(edges)
    shuffled = nx.Graph()
    shuffled.add_nodes_from(names)
    shuffled.add_edges_from(edges)
    assert list(shuffled.nodes) != list(communication.nodes)

    def canonical(graph):
        return {frozenset(edge) for edge in graph.edges}

    rebuilt = build_conflict_graph(shuffled)
    assert canonical(rebuilt) == canonical(scheduler) == canonical(nx.power(shuffled, 2))

    reported = [edge[:: rng.choice((1, -1))] for edge in nx.power(shuffled, 2).edges]
    rng.shuffle(reported)
    rng.shuffle(nodes)
    assert verify_schedule(nodes, colors, scheduler_edges=reported).valid


def test_an_isomorphic_but_different_conflict_graph_is_rejected():
    """The same shape under other names would pass a comparison by isomorphism."""
    nodes = [Node("A", 0, 0), Node("B", 400, 0), Node("C", 5000, 0)]
    colors = {"A": 0, "B": 1, "C": 2}
    right, wrong = [("B", "A")], [("B", "C")]
    assert nx.is_isomorphic(nx.Graph(right), nx.Graph(wrong))
    assert verify_schedule(nodes, colors, scheduler_edges=right).valid
    result = verify_schedule(nodes, colors, scheduler_edges=wrong)
    assert [v.conflict_type for v in result.violations] == ["crosscheck_mismatch"]
    assert "1 missing and 1 extra" in result.violations[0].message


# --- 3. The manifest hash depends on values, not on their notation --------

CONFIG = {"network": {"communication_range_m": 500.1, "inclusive_range": True},
          "scheduling": {"optimization_time_budget_seconds": 30}}  # fmt: skip
CONFIG_YAML = """
scheduling: {optimization_time_budget_seconds: 30.0}
network:
  inclusive_range: yes
  communication_range_m: 5.0010e+2
"""
PLACES = {"A": [0.1, 0], "B": [300.1, 400]}


def test_yaml_and_json_inputs_give_the_same_tdma_manifest_hash(tmp_path):
    configs = {"c.json": json.dumps(CONFIG), "c.yaml": yaml.safe_dump(CONFIG), "d.yaml": CONFIG_YAML}
    places = {
        "n.json": json.dumps(PLACES),
        "m.json": '{"B": {"y": 4.00e2, "x": 300.100}, "A": {"x": 1e-1, "y": -0.0}}',
        "n.csv": "node_id,x_coordinate,y_coordinate\nB,300.1,400.0\nA,.1,0\n",
    }
    for name, text in {**configs, **places}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    inputs = [load_coordinates(tmp_path / name) for name in places]
    # YAML yields floats where the JSON loader yields decimals.
    inputs.append([make_node(k, v) for k, v in yaml.safe_load(yaml.safe_dump(PLACES)).items()])
    results = [
        build_result(nodes, config=load_config(tmp_path / name))
        for name in configs
        for nodes in inputs
    ]
    assert len({result["manifest_sha256"] for result in results}) == 1
    for result in results:
        stored = json.loads(json.dumps(result["manifest"]))
        assert canonical_sha256(stored) == result["manifest_sha256"]
        assert canonical_sha256(yaml.safe_load(yaml.safe_dump(stored))) == canonical_sha256(stored)
    assert results[0]["manifest"]["config"]["network"]["communication_range_m"] == "500.1"


def test_a_number_that_yaml_reads_as_text_is_refused(tmp_path):
    """YAML 1.1 takes ``5e2`` for a string. An error is safe; another hash is not."""
    path = tmp_path / "c.yaml"
    path.write_text("network: {communication_range_m: 5e2}", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(path)


ISOLATION = {"rules": [{"bands": ["5g", "6g"], "min_gap_mhz": 400,
                        "reduced": {"min_gap_mhz": 100, "max_eirp_backoff_qdb": 12}}]}  # fmt: skip


def rrm_hash(site, isolation, now=NOW, budget=2.0):
    return canonical_sha256(
        build_rrm_manifest(
            site, now, WEIGHTS, solver="tabu", budget_seconds=budget,
            model=DEFAULT_PATH_LOSS, isolation=isolation,
        )
    )


def test_yaml_and_json_inputs_give_the_same_rrm_manifest_hash(tmp_path):
    for name, text in (
        ("sku.json", json.dumps(ISOLATION)),  # JSON is YAML too
        ("sku.yaml", yaml.safe_dump(ISOLATION)),
    ):
        (tmp_path / name).write_text(text, encoding="utf-8")
    tables = [load_isolation_file(tmp_path / name) for name in ("sku.json", "sku.yaml")]
    site = replace(generators.generate_site("warehouse", 4, 0), ap_coordinates_m={"ap0": (0.1, 5, 0)})
    assert "[0.1,5.0,0]" in site.to_json()
    (tmp_path / "site.json").write_text(
        site.to_json().replace("[0.1,5.0,0]", "[1.0e-1,5,0]"), encoding="utf-8"
    )
    rewritten = load_site_plan(tmp_path / "site.json")
    from_yaml = SitePlan.from_dict(yaml.safe_load(yaml.safe_dump(json.loads(site.to_json()))))
    hashes = {
        rrm_hash(s, table, budget=budget)
        for s in (site, rewritten, from_yaml)
        for table in tables
        for budget in (2, 2.0)
    }
    assert len(hashes) == 1

    # An integer table entry written as a float is refused, so it cannot drift either.
    (tmp_path / "sku.yaml").write_text(
        yaml.safe_dump(ISOLATION).replace("400", "400.0"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="integers"):
        load_isolation_file(tmp_path / "sku.yaml")


def test_manifest_hashes_do_not_depend_on_the_hash_seed(tmp_path):
    (tmp_path / "c.yaml").write_text(CONFIG_YAML, encoding="utf-8")
    (tmp_path / "n.json").write_text(json.dumps(PLACES), encoding="utf-8")
    site = generators.generate_site("warehouse", 4, 0, tri_band=True)
    (tmp_path / "site.json").write_text(site.to_json(), encoding="utf-8")
    code = """
import sys
from datetime import datetime, timezone
from vera_tdma.cli import build_result
from vera_tdma.config import load_config
from vera_tdma.coordinates import load_coordinates
from vera_tdma.core.manifest import build_rrm_manifest, canonical_sha256
from vera_tdma.io.loaders import load_site_plan
from vera_tdma.rrm.channels import load_isolation_table
from vera_tdma.rrm.interference import DEFAULT_PATH_LOSS
from vera_tdma.rrm.model import RrmWeights
config, nodes, site = sys.argv[1:]
print(build_result(load_coordinates(nodes), config=load_config(config))["manifest_sha256"])
print(canonical_sha256(build_rrm_manifest(
    load_site_plan(site), datetime(2026, 12, 16, 12, tzinfo=timezone.utc), RrmWeights(),
    solver="tabu", budget_seconds=2, model=DEFAULT_PATH_LOSS, isolation=load_isolation_table())))
"""
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code, *(str(tmp_path / n) for n in ("c.yaml", "n.json", "site.json"))],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1", "4242")
    }
    assert len(outputs) == 1
    tdma, rrm = outputs.pop().split()
    here = build_result(load_coordinates(tmp_path / "n.json"), config=load_config(tmp_path / "c.yaml"))
    assert tdma == here["manifest_sha256"]
    assert rrm == rrm_hash(site, load_isolation_table())


# --- 4. Times are UTC, and a grant ends exactly at its expiry -------------


def granted_site(expires_at=NOW):
    grant = AfcGrant(frozenset({1, 5}), 100, expires_at)
    return SitePlan("s", "US", (Radio("r", "ap", "6g", 80, afc=(grant,)),))


STANDARD_POWER = next(
    o
    for o in load_channel_table("US").options["6g"]
    if (o.width_mhz, o.primary, o.power_mode, o.punctured) == (40, 1, "SP", frozenset())
)


@pytest.mark.parametrize(
    "wrong",
    [
        NOW.replace(tzinfo=None),
        (NOW - timedelta(days=365)).replace(tzinfo=None),
        NOW.astimezone(timezone(timedelta(hours=5, minutes=30))),
    ],
    ids=["naive", "naive-long-before-expiry", "other-zone"],
)
def test_every_entry_point_refuses_a_time_that_is_not_utc(wrong):
    site = granted_site()
    calls = {
        "allowed_options": lambda: allowed_options(site.radios[0], site, wrong),
        "verify": lambda: verify_rrm_plan(site, {"r": STANDARD_POWER}, wrong, WEIGHTS),
        "solver": lambda: solve_heuristic(site, wrong, WEIGHTS),
        "gate": lambda: evaluate_rrm_publication(site, wrong, WEIGHTS, solver="greedy"),
        "manifest": lambda: rrm_hash(site, load_isolation_table(), now=wrong),
        "grant": lambda: granted_site(wrong),
        "radar": lambda: replace(site, dfs_non_occupancy_until={52: wrong}),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match="must be timezone-aware UTC"):
            call()
            pytest.fail(f"{name} accepted {wrong!r}")


@pytest.mark.parametrize(
    ("now", "valid"), [(NOW - TICK, True), (NOW, False), (NOW + TICK, False)]
)
def test_a_grant_is_valid_strictly_before_its_expiry(now, valid):
    site = granted_site(expires_at=NOW)
    assert (STANDARD_POWER in allowed_options(site.radios[0], site, now)) is valid
    audit = verify_rrm_plan(site, {"r": STANDARD_POWER}, now, WEIGHTS)
    assert [v.code for v in audit.violations] == ([] if valid else ["AFC_GRANT_EXPIRED"])
    # Any spelling of UTC will do.
    same = now.astimezone(timezone(timedelta(0), "Z"))
    assert verify_rrm_plan(site, {"r": STANDARD_POWER}, same, WEIGHTS) == audit


# --- 5. Time budgets hold inside a single step ----------------------------


class SlowClock:
    """A clock that only moves when the code under test does something expensive."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def costs(self, function, seconds=1.0):
        def slow(*args, **kwargs):
            self.now += seconds
            return function(*args, **kwargs)

        return slow


def test_tabu_stops_within_one_candidate_of_the_deadline():
    """Each trade takes a second here, and one iteration looks at up to a hundred."""
    site = generators.generate_site("multi_floor_office", 20, 0)
    problem = RrmProblem(site, generators.NOW, WEIGHTS)
    state = heuristic._greedy(problem)
    start_cost, clock = state.cost, SlowClock()
    with (
        patch.object(heuristic, "time", clock),
        patch.object(heuristic, "_trade", clock.costs(heuristic._trade)),
    ):
        found = heuristic._tabu_search(state, 25.0, random.Random(0), start_cost)
    assert found.budget_stop
    assert 25 <= clock.now <= 27  # the best trade is worked out once more at the end
    assert found.cost == problem.cost(found.plan) <= start_cost
    assert problem.is_valid(found.plan)


@pytest.mark.parametrize("step", ["moves", "swaps", "chassis", "repair", "within-limit", "kick"])
def test_the_deadline_can_interrupt_every_part_of_one_iteration(step):
    """The clock runs out at the fourth look, all within a single call."""
    site = generators.generate_site("mixed_eirp_duty", 20, 0, tri_band=True)
    problem = RrmProblem(site, generators.NOW, WEIGHTS)
    state = heuristic._greedy(problem)
    tabu = [[0] * len(costs) for costs in problem.alone]
    if step in ("repair", "within-limit"):
        # 0 cannot be met, so every candidate repair is weighed; 10**9 always is.
        plan, limit = state.plan, 0 if step == "repair" else 10**9
        problem = RrmProblem(site, generators.NOW, RrmWeights(max_radio_loss_milli=limit))
        state = heuristic._State(problem)
        state.restore(plan)
        assert (state.excess > 0) is (step == "repair")
    call = {
        "moves": lambda: heuristic._next_moves(state, tabu, 1, None, swaps=False),
        "swaps": lambda: heuristic._best_swap(state, tabu, 1, 0),
        "chassis": lambda: heuristic._best_chassis_move(state, tabu, 1, 0),
        "repair": lambda: heuristic._next_limited_move(state, tabu, 1, None),
        "within-limit": lambda: heuristic._next_limited_move(state, tabu, 1, None),
        "kick": lambda: heuristic._kick(state, list(state.plan), random.Random(0)),
    }[step]
    call()  # without a deadline it completes
    looks = iter(range(10**6))
    state.deadline = 2 if step == "kick" else 3  # a kick moves three radios
    counter = SimpleNamespace(monotonic=lambda: next(looks))
    with patch.object(heuristic, "time", counter), pytest.raises(heuristic._OutOfTime):
        call()
    assert next(looks) == state.deadline + 1
    if step == "repair":
        # The loop that weighs repairs is the expensive one: stop inside it too.
        clock = SlowClock()
        state.deadline = 5.0
        slow = clock.costs(state.excess_after)
        with (
            patch.object(heuristic, "time", clock),
            patch.object(state, "excess_after", slow),
            pytest.raises(heuristic._OutOfTime),
        ):
            call()
        assert clock.now == 5.0


@pytest.mark.parametrize("limit", [None, 900_000])
def test_tabu_keeps_a_tight_budget_in_real_time(limit):
    site = generators.generate_site("auditorium", 60, 0)
    problem = RrmProblem(site, generators.NOW, RrmWeights(max_radio_loss_milli=limit))
    overruns = []
    for budget in (0.02, 0.1, 0.3):
        state = heuristic._greedy(problem)
        deadline = time.monotonic() + budget
        found = heuristic._tabu_search(state, deadline, random.Random(0), state.cost)
        overruns.append(time.monotonic() - deadline)
        assert found.budget_stop
        assert problem.is_valid(found.plan)
    # A shared machine may pause any one run, but hardly all of them.
    assert min(overruns) < 0.05
    assert max(overruns) < 0.5


def test_greedy_looks_again_only_at_radios_that_a_placement_affects():
    """The greedy stage always completes, so it must be fast on tri-band sites."""
    site = generators.generate_site("multi_floor_office", 40, 0, tri_band=True)
    problem = RrmProblem(site, generators.NOW, WEIGHTS)
    with patch.object(heuristic, "_placeable", wraps=heuristic._placeable) as placeable:
        heuristic._greedy(problem)
    # Once per radio, then for the two and one radios left in its chassis.
    assert placeable.call_count == 120 + 40 * (2 + 1)


def crowd():
    rng = random.Random(1)
    nodes = [Node(f"N{i}", rng.uniform(0, 3000), rng.uniform(0, 3000)) for i in range(300)]
    return build_conflict_graph(build_communication_graph(nodes))


def test_kempe_checks_the_time_before_preparing_a_round():
    conflict = crowd()
    colors, _ = dsatur_color(conflict)
    with patch.object(kempe, "BlockedNodes", side_effect=AssertionError("too late")):
        result = kempe.kempe_refine(conflict, colors, deadline=time.monotonic() - 1)
    assert result.budget_exhausted
    assert result.coloring == colors


def test_exact_search_checks_the_time_at_every_step():
    conflict = crowd()
    clock = SlowClock()
    check = clock.costs(exact_solver._remaining_nodes_have_available_colors)
    with (
        patch.object(exact_solver, "perf_counter", clock.monotonic),
        patch.object(exact_solver, "_remaining_nodes_have_available_colors", check),
    ):
        result = exact_solver.solve_exact(conflict, time_limit_seconds=10)
    assert result.status == "BOUNDED"
    assert clock.now <= 10 + 2  # one step may try a few colors before it recurses
    assert all(result.optimal_coloring[a] != result.optimal_coloring[b] for a, b in conflict.edges)
