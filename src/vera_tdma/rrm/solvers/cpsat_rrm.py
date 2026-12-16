"""Exact RRM planning with OR-Tools CP-SAT, and neighborhood search for large sites.

The model grows with channels and interfering pairs, not with pairs of options:

* ``x[v, s]``: radio ``v`` transmits on subchannel ``s``; ``p[v, s]``: ``s`` is its
  primary. Both follow from the one legal option that ``v`` picks.
* For each interfering pair, one literal per direction says that the primary is
  hit and one that a secondary is hit. Costs hang on these literals and are never
  negative, so minimizing makes every literal tell the truth.
* Radios that all interfere with each other pay for every channel they share. This
  follows from the rest, but stated per clique it gives a far better lower bound.

Small sites are solved whole, which can prove the optimum. On large ones the
solver repeatedly frees a few radios that interfere and solves only those: 6 at
first, up to 25 as long as CP-SAT can finish them within its limit.

Costs and bounds are those of ``rrm.objective``. That cost is at least the
verifier's, so the bound does not limit the cost the verifier reports.
"""

import math
import random
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.util import find_spec
from itertools import combinations, pairwise
from typing import Any

from ..channels import IsolationTable
from ..interference import DEFAULT_PATH_LOSS, PathLossModel
from ..model import ChannelOption, RrmWeights, SitePlan
from .heuristic import search
from .problem import RrmProblem, RrmSolverError

STATUS_OPTIMAL = "OPTIMAL"  # proven minimum
STATUS_FEASIBLE = "FEASIBLE"  # all planned work done, nothing proven
STATUS_BUDGET_STOP = "BUDGET_STOP"  # the deadline cut the work short

EXACT_MAX_RADIOS = 25  # larger sites go straight to neighborhood search
_HEURISTIC_SHARE = 0.85  # of the time left; measured to pay more than extra rounds
_EXACT_SHARE = 0.6
_LOAD_SECONDS = 2.0  # the first import in a process can take this long
# CP-SAT's own clock counts work instead of seconds, so these limits stop it at
# the same point on every run.
_EXACT_WORK = 20.0
_ROUND_WORK = 0.1
_SMALLEST, _FIRST, _LARGEST = 4, 6, 25  # radios freed per round
_TANGENTS = 3  # per channel and clique, see ``_add_clique_cuts``
_PATIENCE = 20  # rounds without a gain before a deterministic search ends


@dataclass(frozen=True)
class RrmSolveResult:
    """Best plan found and what was proven about it.

    ``cost_milli`` never exceeds ``heuristic_cost_milli``, which never exceeds
    ``greedy_cost_milli``. ``proven_bound_milli`` is a lower bound for the whole
    site, or ``None``: neighborhood search proves nothing about the whole.
    """

    status: str
    assignment: dict[str, ChannelOption]
    cost_milli: int
    proven_bound_milli: int | None
    greedy_cost_milli: int | None
    heuristic_cost_milli: int | None
    rounds: int
    used_cpsat: bool


def solve_rrm(
    site: SitePlan,
    now: datetime,
    weights: RrmWeights,
    *,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    isolation: IsolationTable | None = None,
    deadline: float | None = None,
    seed: int = 0,
    deterministic: bool = True,
    exact_max_radios: int = EXACT_MAX_RADIOS,
) -> RrmSolveResult:
    """Plan ``site`` with the heuristic, then improve the plan with CP-SAT.

    ``deadline`` is a ``time.monotonic()`` value. With ``deterministic`` CP-SAT
    uses one worker and the search ends by itself, so every run of one OR-Tools
    build gives the same plan unless the status is ``BUDGET_STOP``. Otherwise all
    cores are used and the search goes on until the deadline, which is required.

    Without OR-Tools, or without the time to load it, the heuristic plan is
    returned. Raises ``RrmSolverError`` if no plan that satisfies every rule was
    found.
    """
    if not deterministic and deadline is None:
        raise ValueError("a search that is not deterministic needs a deadline")
    problem = RrmProblem(site, now, weights, model, isolation)
    available = find_spec("ortools") is not None
    plan: list[int] | None = None
    greedy_cost = heuristic_cost = None
    cut_short = False
    try:
        found = search(
            problem, _share(deadline, _HEURISTIC_SHARE) if available else deadline, seed
        )
        plan, cut_short = found.plan, found.budget_stop
        greedy_cost, heuristic_cost = found.greedy_cost, found.cost
    except RrmSolverError:
        if not available:
            raise

    cp_model = _load_cp_model() if available and _time_to_load(deadline) else None
    if available and cp_model is None:
        cut_short = True
    run = _Run(problem, cp_model, plan, deadline, seed, deterministic)
    run.cut_short = cut_short
    if cp_model is not None and not _expired(deadline):
        # Without a plan to start from, only the whole model can find one.
        if len(problem.ids) <= exact_max_radios or plan is None:
            run.solve_whole()
        if run.bound is None or run.plan is None or run.bound < problem.cost(run.plan):
            run.improve_neighborhoods()
    if run.plan is None:
        raise RrmSolverError("no plan that satisfies every rule was found in time")

    cost = problem.cost(run.plan)
    if run.bound == cost:
        status = STATUS_OPTIMAL
    else:
        status = STATUS_BUDGET_STOP if run.cut_short else STATUS_FEASIBLE
    return RrmSolveResult(
        status=status,
        assignment=problem.assignment(run.plan),
        cost_milli=cost,
        proven_bound_milli=run.bound,
        greedy_cost_milli=greedy_cost,
        heuristic_cost_milli=heuristic_cost,
        rounds=run.rounds,
        used_cpsat=cp_model is not None,
    )


def preload() -> None:
    """Import OR-Tools if it is installed, so that no deadline has to pay for it."""
    if find_spec("ortools") is not None:
        _load_cp_model()


def _load_cp_model() -> Any:
    """The ``cp_model`` module. Imported on demand because it is slow."""
    from ortools.sat.python import cp_model

    return cp_model


def _time_to_load(deadline: float | None) -> bool:
    """Whether OR-Tools is loaded, or can be without risking the deadline."""
    if deadline is None or "ortools.sat.python.cp_model" in sys.modules:
        return True
    return deadline - time.monotonic() >= _LOAD_SECONDS


def _expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _share(deadline: float | None, share: float) -> float | None:
    """A deadline after ``share`` of the time that is left."""
    if deadline is None:
        return None
    now = time.monotonic()
    return now + share * max(deadline - now, 0)


class _Run:
    """The incumbent plan and the CP-SAT calls that improve it."""

    def __init__(
        self,
        problem: RrmProblem,
        cp_model: Any,
        plan: list[int] | None,
        deadline: float | None,
        seed: int,
        deterministic: bool,
    ) -> None:
        self.problem = problem
        self.cp_model = cp_model
        self.plan = plan
        self.deadline = deadline
        self.seed = seed
        self.deterministic = deterministic
        self.bound: int | None = None
        self.rounds = 0
        self.cut_short = False

    def solve_whole(self) -> None:
        """Solve the full site; whatever bound CP-SAT proves holds globally."""
        everyone = range(len(self.problem.ids))
        answer, solver = self._solve(everyone, _EXACT_WORK, _share(self.deadline, _EXACT_SHARE))
        if answer == self.cp_model.INFEASIBLE:
            if self.plan is None:
                raise RrmSolverError("no plan can satisfy every rule")
            self.bound = self.problem.cost(self.plan)  # nothing beats the incumbent
        elif (bound := self._proven_bound(answer, solver)) is not None:
            # Plans no better than the incumbent were excluded, so they cap the bound.
            self.bound = bound if self.plan is None else min(bound, self.problem.cost(self.plan))

    def _proven_bound(self, answer: Any, solver: Any) -> int | None:
        if solver is None:
            return None
        bound, best = solver.BestObjectiveBound(), solver.ObjectiveValue()
        if answer == self.cp_model.UNKNOWN and bound == best == 0:
            return None  # stopped before it had any bound; zero is only the default
        # Costs are integers, so a fractional bound rounds up.
        return math.ceil(bound - 1e-6) if math.isfinite(bound) else None

    def improve_neighborhoods(self) -> None:
        """Large neighborhood search: free some radios, solve them exactly, repeat."""
        rng = random.Random(self.seed)
        problem = self.problem
        largest = min(_LARGEST, max(2, len(problem.ids) * 2 // 5))  # freeze 60% or more
        size, idle = min(_FIRST, largest), 0
        while self.plan is not None and not (self.deterministic and idle >= _PATIENCE):
            if _expired(self.deadline):
                self.cut_short = True
                return
            free = _hot_neighborhood(problem, self.plan, rng, size)
            before = problem.cost(self.plan)
            answer, _ = self._solve(free, _ROUND_WORK, self.deadline)
            self.rounds += 1
            idle = 0 if problem.cost(self.plan) < before else idle + 1
            if answer in (self.cp_model.OPTIMAL, self.cp_model.INFEASIBLE):
                size = min(size + 1, largest)  # solved completely: try more radios
            else:
                size = max(size - 1, min(_SMALLEST, largest))

    def _solve(
        self, free: Iterable[int], work: float, deadline: float | None
    ) -> tuple[Any, Any]:
        """Optimize the radios in ``free`` and keep the answer if it is better.

        The solver is ``None`` if building the model took all the time there was.
        """
        built = _Model(self.problem, self.cp_model, sorted(free), self.plan)
        solver = self.cp_model.CpSolver()
        solver.parameters.random_seed = self.seed
        # Every clause goes into the linear relaxation, which is what proves bounds.
        solver.parameters.linearization_level = 2
        if self.deterministic:
            solver.parameters.num_search_workers = 1
            solver.parameters.max_deterministic_time = work
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.cut_short = True
                return self.cp_model.UNKNOWN, None
            solver.parameters.max_time_in_seconds = remaining
        answer = solver.Solve(built.model)
        if _expired(deadline):
            self.cut_short = True
        if answer == self.cp_model.MODEL_INVALID:
            raise RuntimeError(f"CP-SAT rejected the model: {built.model.Validate()}")
        if answer in (self.cp_model.OPTIMAL, self.cp_model.FEASIBLE):
            plan = built.plan(solver)
            if not self.problem.is_valid(plan):
                raise RuntimeError("CP-SAT returned a plan that breaks a rule")
            cost = self.problem.cost(plan)
            if answer == self.cp_model.OPTIMAL and cost != round(solver.ObjectiveValue()):
                raise RuntimeError("the CP-SAT model disagrees with the cost function")
            if self.plan is None or cost < self.problem.cost(self.plan):
                self.plan = plan
        return answer, solver


def _hot_neighborhood(
    problem: RrmProblem, plan: Sequence[int], rng: random.Random, size: int
) -> list[int]:
    """A random costly radio and the ``size - 1`` that interfere with it most."""
    count = len(plan)
    losses = problem.losses(plan)
    heat = [problem.alone[v][o] + losses[v] for v, o in enumerate(plan)]
    # Each radio is the center in turn, roughly from the hottest to the coolest.
    ranked = sorted(range(count), key=lambda v: (-heat[v], v))
    center = ranked[min(int(rng.expovariate(4 / count)), count - 1)]
    chosen = [center]
    coupling = [0.0] * count
    while len(chosen) < min(size, count):
        last = chosen[-1]
        for u in problem.neighbors[last]:
            # What the pair costs now, then what it could cost on a shared channel.
            now = problem.loss(u, plan[u], last, plan[last])
            now += problem.loss(last, plan[last], u, plan[u])
            worst = problem.weights[u, last].primary_milli[20]
            worst += problem.weights[last, u].primary_milli[20]
            coupling[u] += (now + worst / 4) * (0.5 + rng.random())
        for u in problem.partners[last]:
            coupling[u] += 1000
        taken = set(chosen)
        chosen.append(
            max((v for v in range(count) if v not in taken), key=lambda v: (coupling[v], -v))
        )
    return chosen


class _Model:
    """CP-SAT model of the radios in ``free``; all others keep their option."""

    def __init__(
        self,
        problem: RrmProblem,
        cp_model: Any,
        free: Sequence[int],
        incumbent: Sequence[int] | None,
    ) -> None:
        self.problem = problem
        self.model = cp_model.CpModel()
        self.free = free
        self.incumbent = incumbent
        self.pick: dict[int, list[Any]] = {}
        self.terms: list[Any] = []  # the objective
        self.loss_terms: dict[int, list[Any]] = {v: [] for v in free}
        self._occupied: dict[int, dict[int, Any]] = {}
        self._primary: dict[int, dict[int, Any]] = {}
        self._secondary: dict[int, dict[int, Any]] = {}
        self._literals: dict[tuple[int, str, int], Any] = {}

        self._pair_terms: dict[tuple[int, int], list[Any]] = {}

        inside = set(free)
        costs = {v: self._costs(v, inside) for v in free}
        useful = self._useful(costs)
        for v in free:
            self._add_radio(v, costs[v], useful[v])
        for v in free:
            for u in problem.neighbors[v]:
                if u in inside:
                    self._add_interference(u, v)
            for u in problem.partners[v]:
                if u in inside and u < v:
                    self._add_isolation(u, v)
        self._add_clique_cuts()
        if problem.limit is not None:
            self._add_loss_limits(problem.limit, inside)
        cost = sum(self.terms) + self._frozen_cost(inside)
        if incumbent is not None:
            # Only better plans count. If there are none, the incumbent is optimal.
            self.model.Add(cost <= problem.cost(incumbent) - 1)
        self.model.Minimize(cost)

    def plan(self, solver: Any) -> list[int]:
        plan = list(self.incumbent) if self.incumbent is not None else [0] * len(self.problem.ids)
        for v, picks in self.pick.items():
            plan[v] = next(o for o, literal in enumerate(picks) if solver.Value(literal))
        return plan

    # --- one radio

    def _costs(self, v: int, inside: set[int]) -> list[int]:
        """Cost of each option, including all that frozen neighbors add to it."""
        costs = self.problem.alone[v]
        if self.incumbent is not None:
            for u in self.problem.neighbors[v]:
                if u not in inside:
                    vector = self.problem.vector(v, u, self.incumbent[u])
                    costs = [c + extra for c, extra in zip(costs, vector, strict=True)]
        return costs

    def _useful(self, costs: dict[int, list[int]]) -> dict[int, list[bool]]:
        """Which options can still be part of a plan as good as the incumbent.

        Interference among free radios only adds cost. So if one option alone
        exceeds the cheapest by more than the incumbent does in total, it is out.
        """
        problem, plan = self.problem, self.incumbent
        if plan is None:
            return {v: [True] * len(values) for v, values in costs.items()}
        inside = set(costs)
        slack = sum(values[plan[v]] - min(values) for v, values in costs.items()) + sum(
            problem.loss(u, plan[u], v, plan[v])
            for v in costs
            for u in problem.neighbors[v]
            if u in inside
        )
        useful = {}
        for v, values in costs.items():
            ceiling = min(values) + slack
            useful[v] = [c <= ceiling for c in values]
            for u in problem.partners[v]:
                if u not in inside:
                    for o in problem.forbidden(v, u, plan[u]):
                        useful[v][o] = False
        return useful

    def _add_radio(self, v: int, costs: list[int], useful: list[bool]) -> None:
        model, domain = self.model, self.problem.domains[v]
        # Ruled-out options are the constant 0, so option numbers stay the same.
        picks = [model.NewBoolVar("") if keep else 0 for keep in useful]
        model.AddExactlyOne(literal for literal, keep in zip(picks, useful, strict=True) if keep)
        self.pick[v] = picks
        if self.incumbent is not None:
            for o, keep in enumerate(useful):
                if keep:
                    model.AddHint(picks[o], o == self.incumbent[v])
        self.terms += [c * literal for c, literal in zip(costs, picks, strict=True) if c]

        kept = [option for option, keep in zip(domain.options, useful, strict=True) if keep]
        channels = sorted({s for option in kept for s in option.subchannels})
        occupied, primary, secondary = {}, {}, {}
        for s in channels:
            bit = 1 << s
            as_primary = [picks[o] for o, mask in enumerate(domain.primary) if mask == bit]
            as_secondary = [
                picks[o]
                for o, mask in enumerate(domain.active)
                if mask & bit and domain.primary[o] != bit
            ]
            occupied[s] = self._any_of(as_primary + as_secondary)
            primary[s] = self._any_of(as_primary)
            secondary[s] = self._any_of(as_secondary)
        self._occupied[v], self._primary[v], self._secondary[v] = occupied, primary, secondary

    def _any_of(self, picks: list[Any]) -> Any:
        """A literal equal to the sum of ``picks``, of which at most one is true."""
        literal = self.model.NewBoolVar("")
        self.model.Add(sum(picks) == literal)
        return literal

    def _size_at_least(self, v: int, size: int) -> Any:
        key = (v, "size", size)
        if key not in self._literals:
            sizes = self.problem.domains[v].size
            self._literals[key] = self._any_of(
                [self.pick[v][o] for o, n in enumerate(sizes) if n >= size]
            )
        return self._literals[key]

    def _width_at_most(self, v: int, width: int) -> Any:
        key = (v, "width", width)
        if key not in self._literals:
            widths = self.problem.domains[v].width
            self._literals[key] = self._any_of(
                [self.pick[v][o] for o, w in enumerate(widths) if w <= width]
            )
        return self._literals[key]

    # --- two radios

    def _add_interference(self, u: int, v: int) -> None:
        """What ``v`` loses to ``u``."""
        problem, weight = self.problem, self.problem.weights[u, v]
        mine, theirs = problem.domains[v], problem.domains[u]
        sizes = sorted(set(mine.size))
        by_width = list(weight.primary_milli.values())  # 20 MHz first, never increasing
        widths = sorted(set(theirs.width))
        if by_width[widths[0]] > 0:
            hit = self._overlap(self._primary[v], self._occupied[u])
            if hit is not None:
                # weight(width of u) * size(v), split into steps that are all >= 0.
                for step, narrow in _falling_steps([by_width[w] for w in widths]):
                    for more, size in _rising_steps(sizes):
                        conditions = [hit]
                        if narrow is not None:
                            conditions.append(self._width_at_most(u, widths[narrow]))
                        if size is not None:
                            conditions.append(self._size_at_least(v, size))
                        self._charge(u, v, step * more, conditions)

        secondary = weight.secondary_milli
        wide = [size - 1 for size in sizes if size > 1]
        if secondary == 0 or not wide:
            return
        if mine.can_puncture:
            for s, literal in self._secondary[v].items():
                if s in self._occupied[u]:
                    self._charge(u, v, secondary, [literal, self._occupied[u][s]])
            return
        hit = self._overlap(self._secondary[v], self._occupied[u])
        if hit is not None:
            for more, lost in _rising_steps(wide):
                conditions = [hit] if lost is None else [hit, self._size_at_least(v, lost + 1)]
                self._charge(u, v, secondary * more, conditions)

    def _overlap(self, first: dict[int, Any], second: dict[int, Any]) -> Any | None:
        """A literal that is true if both are true on any one channel."""
        shared = [s for s in first if s in second]
        if not shared:
            return None
        hit = self.model.NewBoolVar("")
        for s in shared:
            self.model.AddBoolOr([first[s].Not(), second[s].Not(), hit])
        return hit

    def _charge(self, u: int, v: int, cost: int, conditions: list[Any]) -> None:
        """Add ``cost`` to what ``v`` loses to ``u`` when all conditions hold."""
        if cost < 0:
            raise ValueError("interference must not have a negative cost")
        if len(conditions) == 1:
            literal = conditions[0]
        else:
            literal = self.model.NewBoolVar("")
            self.model.AddBoolOr([*(c.Not() for c in conditions), literal])
        self.terms.append(cost * literal)
        self.loss_terms[v].append(cost * literal)
        self._pair_terms.setdefault((min(u, v), max(u, v)), []).append(cost * literal)

    def _add_clique_cuts(self) -> None:
        """Bound what groups of mutually interfering radios pay on each channel.

        If ``k`` radios of a clique transmit on one channel, ``k (k - 1) / 2`` of
        their pairs overlap there, and each pair has a least price for that. The
        curve is stated by its tangents ``t k - t (t + 1) / 2``.
        """
        price = {
            pair: self.problem.overlap_price(*pair)
            for pair, terms in self._pair_terms.items()
            if terms
        }
        price = {pair: least for pair, least in price.items() if least > 0}
        overlaps: dict[tuple[int, int], dict[int, Any]] = {
            (u, v): {
                s: self.model.NewBoolVar("") for s in self._occupied[u] if s in self._occupied[v]
            }
            for u, v in price
        }
        for pair, least in price.items():
            for s, literal in overlaps[pair].items():
                self.model.AddImplication(literal, self._occupied[pair[0]][s])
                self.model.AddImplication(literal, self._occupied[pair[1]][s])
            if overlaps[pair]:
                self.model.Add(
                    sum(self._pair_terms[pair]) >= least * sum(overlaps[pair].values())
                )
        for clique in _clique_cover(price):
            for s in sorted({s for v in clique for s in self._occupied[v]}):
                users = [self._occupied[v][s] for v in clique if s in self._occupied[v]]
                shared = [
                    overlaps[pair][s] for pair in combinations(clique, 2) if s in overlaps[pair]
                ]
                for t in range(1, min(len(users), _TANGENTS + 1)):
                    self.model.Add(t * sum(users) - t * (t + 1) // 2 <= sum(shared))

    def _add_isolation(self, u: int, v: int) -> None:
        for o, literal in enumerate(self.pick[u]):
            banned = self.problem.forbidden(v, u, o)
            if banned:
                self.model.AddAtMostOne([literal, *(self.pick[v][i] for i in sorted(banned))])

    # --- everything else

    def _add_loss_limits(self, limit: int, inside: set[int]) -> None:
        problem, plan = self.problem, self.incumbent
        for v in self.free:
            terms = list(self.loss_terms[v])
            if plan is not None:
                for u in problem.neighbors[v]:
                    if u not in inside:
                        terms += [
                            problem.loss(u, plan[u], v, o) * literal
                            for o, literal in enumerate(self.pick[v])
                        ]
            if terms:
                self.model.Add(sum(terms) <= limit)
        if plan is None:
            return
        for w in range(len(problem.ids)):
            near = [u for u in problem.neighbors[w] if u in inside]
            if w in inside or not near:
                continue
            fixed = sum(
                problem.loss(u, plan[u], w, plan[w])
                for u in problem.neighbors[w]
                if u not in inside
            )
            moving = [
                problem.loss(u, o, w, plan[w]) * literal
                for u in near
                for o, literal in enumerate(self.pick[u])
            ]
            self.model.Add(sum(moving) <= limit - fixed)

    def _frozen_cost(self, inside: set[int]) -> int:
        """Cost among the frozen radios, so that the objective is the site's cost."""
        plan, problem = self.incumbent, self.problem
        if plan is None:
            return 0
        frozen = [v for v in range(len(plan)) if v not in inside]
        return sum(
            problem.alone[v][plan[v]]
            + sum(
                problem.loss(u, plan[u], v, plan[v])
                for u in problem.neighbors[v]
                if u not in inside
            )
            for v in frozen
        )


def _clique_cover(price: dict[tuple[int, int], int]) -> list[list[int]]:
    """Sorted cliques that contain every pair, grown from the dearest pair left."""
    neighbors: dict[int, set[int]] = {}
    for u, v in price:
        neighbors.setdefault(u, set()).add(v)
        neighbors.setdefault(v, set()).add(u)
    cliques = []
    covered: set[tuple[int, int]] = set()
    for pair in sorted(price, key=lambda pair: (-price[pair], pair)):
        if pair in covered:
            continue
        clique = list(pair)
        candidates = neighbors[pair[0]] & neighbors[pair[1]]
        while candidates:
            # The radio whose cheapest link to the clique is dearest.
            best = max(
                candidates,
                key=lambda w: (min(price[min(w, m), max(w, m)] for m in clique), -w),
            )
            clique.append(best)
            candidates = candidates & neighbors[best]
        clique.sort()
        cliques.append(clique)
        covered.update(combinations(clique, 2))
    return cliques


def _rising_steps(values: Sequence[int]) -> list[tuple[int, int | None]]:
    """Split sorted values into ``(increment, value that starts it)``.

    ``None`` marks the first step, which always applies.
    """
    steps: list[tuple[int, int | None]] = [(values[0], None)]
    steps += [(b - a, b) for a, b in pairwise(values)]
    return steps


def _falling_steps(values: Sequence[int]) -> list[tuple[int, int | None]]:
    """Split values that never increase into ``(extra, last index that pays it)``."""
    steps: list[tuple[int, int | None]] = [(values[-1], None)] if values[-1] else []
    steps += [
        (a - b, i) for i, (a, b) in enumerate(pairwise(values)) if a != b
    ]
    return steps
