"""RRM solvers: legal plans, true costs, real optima, repeatable results."""

import importlib.util
import random
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vera_tdma.rrm.channels import allowed_options, load_channel_table
from vera_tdma.rrm.model import AfcGrant, Radio, RrmWeights, SitePlan
from vera_tdma.rrm.objective import RrmObjectiveModel
from vera_tdma.rrm.solvers import cpsat_rrm, heuristic
from vera_tdma.rrm.solvers.cpsat_rrm import solve_rrm
from vera_tdma.rrm.solvers.heuristic import solve_heuristic
from vera_tdma.rrm.solvers.problem import RrmProblem, RrmSolverError
from vera_tdma.verify.rrm_verifier import verify_rrm_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=1)
US = load_channel_table("US")
WEIGHTS = RrmWeights()
SITES = [
    ("multi_floor_office", 30),
    ("auditorium", 40),
    ("warehouse", 30),
    ("mixed_eirp_duty", 30),
]
needs_cpsat = pytest.mark.skipif(
    importlib.util.find_spec("ortools") is None, reason="needs the cpsat extra"
)


@cache
def site_of(family, n_aps, seed=0, bands=("5g",)):
    return generators.generate_site(family, n_aps, seed, bands)


def in_seconds(seconds):
    return time.monotonic() + seconds


def check(site, result, weights=WEIGHTS):
    """The plan is legal, and its cost is the objective's and not below the exact one."""
    audit = verify_rrm_plan(site, result.assignment, NOW, weights)
    assert audit.violations == ()
    ours = RrmObjectiveModel.build(site, weights).cost_milli(result.assignment)
    assert result.cost_milli == ours >= audit.cost_milli


def only_channels(site, channels):
    """The same site with every other 5 GHz channel under radar non-occupancy."""
    blocked = {s: LATER for s in US.subchannels["5g"] if s not in channels}
    return replace(site, dfs_non_occupancy_until=blocked)


def optimum(site, weights=WEIGHTS):
    """The least objective cost, by branch and bound over every legal plan."""
    model = RrmObjectiveModel.build(site, weights)
    options = {
        r.radio_id: [
            o for o in allowed_options(r, site, NOW) if r.eirp_qdbm <= US.max_eirp_qdbm(o)
        ]
        for r in site.radios
    }
    graph = model.interference.weights
    best = solve_heuristic(site, NOW, weights).cost_milli + 1

    def pair(u, a, v, b):
        return model.pair_milli(u, a, v, b) + model.pair_milli(v, b, u, a)

    pair = cache(pair)

    def search(cost, waiting):
        nonlocal best
        if not waiting:
            best = min(best, cost)
            return
        # No radio can do better than its cheapest option against those placed so far.
        if cost + sum(min(c for c, _ in costs) for costs in waiting.values()) >= best:
            return
        v = max(waiting, key=lambda name: min(c for c, _ in waiting[name]))
        rest = {u: costs for u, costs in waiting.items() if u != v}
        for extra, option in sorted(waiting[v], key=lambda item: (item[0], item[1].sort_key)):
            search(
                cost + extra,
                {
                    u: [(c + pair(u, o, v, option), o) for c, o in costs]
                    if (u, v) in graph
                    else costs
                    for u, costs in rest.items()
                },
            )

    search(0, {v: [(model.option_milli(v, o), o) for o in options[v]] for v in options})
    return best


# --- The integer problem against the objective ----------------------------


@pytest.mark.parametrize("bands", [("5g",), ("6g",)])
def test_problem_prices_plans_like_the_objective(bands):
    rng = random.Random(1)
    for family in generators.FAMILIES:
        site = site_of(family, 40, 2, bands)
        # Give some radios what the generator never does: puncturing and standard power.
        grant = AfcGrant(frozenset(range(1, 94, 4)), 144, LATER)
        site = replace(
            site,
            radios=tuple(
                replace(r, can_puncture=i % 8 == 0, afc=(grant,) if i % 3 == 0 else ())
                for i, r in enumerate(site.radios)
            ),
        )
        problem = RrmProblem(site, NOW, WEIGHTS)
        for _ in range(5):
            plan = [rng.randrange(len(domain.options)) for domain in problem.domains]
            named = problem.assignment(plan)
            assert problem.cost(plan) == problem.objective.cost_milli(named)
            assert verify_rrm_plan(site, named, NOW, WEIGHTS).violations == ()
            v = rng.randrange(len(plan))
            for u in problem.neighbors[v][:5]:
                names = problem.ids[v], problem.ids[u]
                theirs = named[names[1]]
                assert problem.vector(v, u, plan[u]) == [
                    problem.objective.pair_milli(names[1], theirs, names[0], mine)
                    + problem.objective.pair_milli(names[0], mine, names[1], theirs)
                    for mine in problem.domains[v].options
                ]


def test_options_over_the_eirp_limit_are_never_candidates():
    radio = Radio("r", "ap", "5g", 100)  # 25 dBm: too loud for the 24 dBm DFS sub-bands
    domain = RrmProblem(SitePlan("s", "US", (radio,)), NOW, WEIGHTS).domains[0]
    assert domain.options
    assert all(US.max_eirp_qdbm(o) >= 100 for o in domain.options)
    assert len(domain.options) < len(allowed_options(radio, SitePlan("s", "US", (radio,)), NOW))


def test_incremental_state_matches_a_fresh_computation():
    site = site_of("mixed_eirp_duty", 30)
    weights = replace(WEIGHTS, max_radio_loss_milli=2000)
    problem = RrmProblem(site, NOW, weights)
    state = heuristic._greedy(problem)
    rng = random.Random(0)
    for _ in range(60):
        v = rng.randrange(len(state.plan))
        option = rng.randrange(len(problem.domains[v].options))
        expected = state.losses_after(v, option)
        trade = heuristic._trade(state, v, problem.neighbors[v][0])
        if trade is not None:
            traded = list(state.plan)
            traded[v], traded[problem.neighbors[v][0]] = trade[0], trade[1]
            assert problem.cost(traded) == state.cost + trade[2]
        state.assign(v, option)
        assert state.cost == problem.cost(state.plan)
        assert state.losses == expected == problem.losses(state.plan)


# --- The four families ----------------------------------------------------


@pytest.mark.parametrize(("family", "n_aps"), SITES)
def test_plans_are_legal_and_each_stage_improves(family, n_aps):
    site = site_of(family, n_aps)
    result = solve_rrm(site, NOW, WEIGHTS, deadline=in_seconds(3))
    check(site, result)
    assert result.cost_milli <= result.heuristic_cost_milli < result.greedy_cost_milli
    assert result.proven_bound_milli is None  # too large to solve whole
    assert result.status in ("FEASIBLE", "BUDGET_STOP")


@pytest.mark.parametrize("family", generators.FAMILIES)
@pytest.mark.parametrize(("n_aps", "budget", "limit"), [(50, 1.4, 2.0), (100, 4.0, 5.0)])
def test_deadline_holds(family, n_aps, budget, limit):
    if family == "auditorium":
        n_aps = min(n_aps, 80)  # the family's largest size
    site = site_of(family, n_aps)
    started = time.monotonic()
    result = solve_rrm(site, NOW, WEIGHTS, deadline=started + budget)
    assert time.monotonic() - started < limit
    check(site, result)
    assert result.cost_milli <= result.greedy_cost_milli


def test_a_deadline_in_the_past_still_gives_a_legal_plan():
    site = site_of("warehouse", 30)
    result = solve_rrm(site, NOW, WEIGHTS, deadline=in_seconds(-1))
    check(site, result)
    assert result.status == "BUDGET_STOP"
    assert result.cost_milli == result.greedy_cost_milli


def test_never_worse_than_a_legal_live_plan():
    site = site_of("multi_floor_office", 30)
    good = solve_heuristic(site, NOW, WEIGHTS)
    site = replace(
        site, radios=tuple(replace(r, live_option=good.assignment[r.radio_id]) for r in site.radios)
    )
    again = solve_heuristic(site, NOW, WEIGHTS, deadline=in_seconds(-1))
    assert again.assignment == good.assignment
    assert again.greedy_cost_milli > again.cost_milli


# --- Optimality -----------------------------------------------------------


@needs_cpsat
@pytest.mark.parametrize("family", ["multi_floor_office", "warehouse", "mixed_eirp_duty"])
@pytest.mark.parametrize("n_aps", [8, 10, 12])
def test_small_sites_are_solved_to_the_true_optimum(family, n_aps):
    """Three channels per radio keep the search over every plan affordable."""
    site = site_of(family, n_aps, 0, ("2g4",))
    # Twelve crowded radios: the optimum is found, but its proof takes too long.
    hard = (family, n_aps) == ("mixed_eirp_duty", 12)
    with patch.object(cpsat_rrm, "_EXACT_WORK", 1.0 if hard else cpsat_rrm._EXACT_WORK):
        result = solve_rrm(site, NOW, WEIGHTS)
    check(site, result)
    assert result.cost_milli == optimum(site)
    assert hard or result.status == "OPTIMAL"
    assert (result.status == "OPTIMAL") == (result.proven_bound_milli == result.cost_milli)


@needs_cpsat
@pytest.mark.parametrize(
    ("family", "n_aps"), [("multi_floor_office", 8), ("multi_floor_office", 10), ("warehouse", 8)]
)
def test_optimum_is_proven_on_the_full_5_ghz_band(family, n_aps):
    site = site_of(family, n_aps)
    result = solve_rrm(site, NOW, WEIGHTS)
    check(site, result)
    assert result.status == "OPTIMAL"
    assert result.cost_milli == result.proven_bound_milli


@needs_cpsat
@pytest.mark.parametrize("seed", range(6))
def test_optimum_with_every_kind_of_interference(seed):
    """Random directed weights, duty cycles and puncturing, without the heuristic's help."""
    rng = random.Random(seed)
    radios = tuple(
        Radio(
            f"r{i}",
            f"ap{i}",
            "5g",
            72,
            duty_cycle_milli=rng.randint(100, 1000),
            can_puncture=rng.random() < 0.5,
        )
        for i in range(5)
    )
    rssi = {
        (u.radio_id, v.radio_id): rng.randint(-370, -270) for u in radios for v in radios if u != v
    }
    site = only_channels(SitePlan("s", "US", radios, rssi), {36, 40, 44, 48})
    weights = replace(WEIGHTS, beta_milli={"2g4": 0, "5g": rng.choice([0, 300, 1000]), "6g": 0})
    expected = optimum(site, weights)
    with patch.object(cpsat_rrm, "search", side_effect=RrmSolverError("switched off")):
        result = solve_rrm(site, NOW, weights)
    check(site, result, weights)
    assert (result.status, result.cost_milli) == ("OPTIMAL", expected)
    assert result.proven_bound_milli == expected
    assert result.heuristic_cost_milli is None


@needs_cpsat
def test_neighborhood_search_reaches_the_optimum_the_exact_model_proves():
    site = site_of("warehouse", 8)
    exact = solve_rrm(site, NOW, WEIGHTS)
    poor = heuristic._greedy(RrmProblem(site, NOW, WEIGHTS))
    start = heuristic.SearchResult(poor.plan, poor.cost, poor.cost, 0, False)
    with patch.object(cpsat_rrm, "search", return_value=start):
        local = solve_rrm(site, NOW, WEIGHTS, exact_max_radios=0)
    assert poor.cost > exact.cost_milli
    assert local.cost_milli == exact.cost_milli
    assert local.status == "FEASIBLE"  # reached, but not proven by this route
    assert local.proven_bound_milli is None
    assert local.rounds > 0


@needs_cpsat
def test_cpsat_stopped_at_once_proves_nothing():
    """Stopped before it has a bound, CP-SAT reports 0, as if no plan could cost less."""
    site = site_of("warehouse", 8)
    with (
        patch.object(cpsat_rrm, "_EXACT_WORK", 1e-9),
        patch.object(cpsat_rrm._Run, "improve_neighborhoods"),
    ):
        result = solve_rrm(site, NOW, WEIGHTS)
    assert result.cost_milli < 0  # so a bound of 0 would be false
    assert result.proven_bound_milli is None
    assert result.status == "FEASIBLE"


@needs_cpsat
def test_time_may_run_out_while_the_model_is_built():
    site = site_of("warehouse", 8)
    with patch.object(cpsat_rrm, "_EXACT_SHARE", 0.0):
        result = solve_rrm(site, NOW, WEIGHTS, deadline=in_seconds(30))
    check(site, result)
    assert (result.status, result.proven_bound_milli) == ("BUDGET_STOP", None)
    assert result.used_cpsat


@needs_cpsat
def test_only_the_default_bound_is_rejected():
    cp_model = cpsat_rrm._load_cp_model()
    problem = RrmProblem(site_of("warehouse", 8), NOW, WEIGHTS)
    run = cpsat_rrm._Run(problem, cp_model, None, None, 0, True)

    def proven(answer, bound, best):
        solver = SimpleNamespace(BestObjectiveBound=lambda: bound, ObjectiveValue=lambda: best)
        return run._proven_bound(answer, solver)

    assert proven(cp_model.UNKNOWN, 0.0, 0.0) is None
    assert proven(cp_model.UNKNOWN, float("-inf"), 0.0) is None
    assert proven(cp_model.UNKNOWN, -950.0, 201070.0) == -950
    assert proven(cp_model.FEASIBLE, -950.4, -508.0) == -950
    assert proven(cp_model.OPTIMAL, 0.0, 0.0) == 0  # a real zero


def test_a_lone_radio_does_not_puncture():
    """A punctured channel earns less, so only interference can justify it."""
    radio = Radio("r", "ap", "5g", 72, can_puncture=True)
    site = SitePlan("s", "US", (radio,))
    chosen = solve_rrm(site, NOW, WEIGHTS).assignment["r"]
    assert (chosen.width_mhz, chosen.punctured) == (160, frozenset())


def test_puncturing_is_used_where_it_avoids_interference():
    live = next(o for o in US.options["5g"] if o.width_mhz == 20 and o.primary == 48)
    radios = (
        Radio("narrow", "ap1", "5g", 72, live_option=live),  # moving it costs too much
        Radio("wide", "ap2", "5g", 72, can_puncture=True),
    )
    rssi = {("narrow", "wide"): -200, ("wide", "narrow"): -200}
    site = only_channels(SitePlan("s", "US", radios, rssi), {36, 40, 44, 48})
    weights = RrmWeights({"2g4": 0, "5g": 900, "6g": 0}, lambda_v_milli=5000)
    result = solve_rrm(site, NOW, weights)
    assert result.cost_milli == -1426  # 900 * log2(3), and no interference at all
    assert result.assignment["wide"].punctured == {48}


# --- Constraints between radios -------------------------------------------


def test_chassis_isolation_is_respected():
    site = site_of("multi_floor_office", 20, 1, ("5g", "6g"))
    quiet = replace(site, radios=tuple(replace(r, eirp_qdbm=72) for r in site.radios))
    for case in (site, quiet):
        check(case, solve_heuristic(case, NOW, WEIGHTS, deadline=in_seconds(2)))
        check(case, solve_rrm(case, NOW, WEIGHTS, deadline=in_seconds(4)))


def test_chassis_without_a_rule_has_no_plan():
    twins = (Radio("a", "ap", "5g", 72), Radio("b", "ap", "5g", 72))
    site = SitePlan("s", "US", twins, {("a", "b"): -400, ("b", "a"): -400})
    for solve in (solve_heuristic, solve_rrm):
        with pytest.raises(RrmSolverError):
            solve(site, NOW, WEIGHTS)


@pytest.mark.parametrize("family", ["multi_floor_office", "warehouse"])
def test_loss_limit_is_respected(family):
    site = site_of(family, 30)
    free = solve_heuristic(site, NOW, WEIGHTS)
    losses = verify_rrm_plan(site, free.assignment, NOW, WEIGHTS).radio_loss_milli
    tight = replace(WEIGHTS, max_radio_loss_milli=max(losses.values()) * 4 // 5)
    assert not verify_rrm_plan(site, free.assignment, NOW, tight).valid
    check(site, solve_heuristic(site, NOW, tight, deadline=in_seconds(5)), tight)
    check(site, solve_rrm(site, NOW, tight, deadline=in_seconds(6)), tight)


def test_impossible_loss_limit_is_reported():
    radios = tuple(Radio(f"r{i}", f"ap{i}", "5g", 72) for i in range(3))
    rssi = {(u.radio_id, v.radio_id): -200 for u in radios for v in radios if u != v}
    site = only_channels(SitePlan("s", "US", radios, rssi), {36, 40})
    for solve in (solve_heuristic, solve_rrm):
        with pytest.raises(RrmSolverError):
            solve(site, NOW, replace(WEIGHTS, max_radio_loss_milli=500))


def test_radio_without_a_legal_option_is_named():
    site = SitePlan("s", "US", (Radio("loud", "ap", "5g", 200),))
    with pytest.raises(RrmSolverError, match="loud"):
        solve_rrm(site, NOW, WEIGHTS)


# --- Repeatability and the optional dependency ----------------------------


def test_same_seed_gives_the_same_plan():
    site = site_of("warehouse", 30)
    shuffled = replace(site, radios=tuple(reversed(site.radios)))
    first, second = (solve_rrm(s, NOW, WEIGHTS, seed=7) for s in (site, shuffled))
    assert first == second
    assert first.status == "FEASIBLE"  # ended by itself, not by the clock
    check(site, first)


def test_without_ortools_the_heuristic_plan_is_returned():
    site = site_of("warehouse", 30)
    with patch.object(cpsat_rrm, "find_spec", return_value=None):
        result = solve_rrm(site, NOW, WEIGHTS)
    assert not result.used_cpsat
    assert (result.status, result.proven_bound_milli) == ("FEASIBLE", None)
    assert result.cost_milli == result.heuristic_cost_milli < result.greedy_cost_milli
    check(site, result)


@needs_cpsat
def test_loading_ortools_may_not_use_up_the_deadline():
    site = site_of("warehouse", 30)
    modules = {k: m for k, m in sys.modules.items() if k != "ortools.sat.python.cp_model"}
    with (
        patch.dict(sys.modules, modules, clear=True),
        patch.object(cpsat_rrm, "_load_cp_model", side_effect=AssertionError("too late to load")),
    ):
        result = solve_rrm(site, NOW, WEIGHTS, deadline=in_seconds(1))
    assert (result.status, result.used_cpsat) == ("BUDGET_STOP", False)
    assert result.cost_milli < result.greedy_cost_milli
    check(site, result)


@needs_cpsat
def test_parallel_search_needs_and_keeps_a_deadline():
    site = site_of("warehouse", 30)
    with pytest.raises(ValueError, match="deadline"):
        solve_rrm(site, NOW, WEIGHTS, deterministic=False)
    result = solve_rrm(site, NOW, WEIGHTS, deterministic=False, deadline=in_seconds(1.5))
    assert result.status == "BUDGET_STOP"
    check(site, result)
