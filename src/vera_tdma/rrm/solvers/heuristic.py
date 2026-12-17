"""Fast RRM planning: greedy construction, then tabu search.

Both stages work on ``RrmProblem`` and never call a verifier. Every plan they
return respects each rule the problem encodes; the caller still has it verified.
"""

import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from operator import add, sub

from ..channels import IsolationTable
from ..interference import DEFAULT_PATH_LOSS, PathLossModel
from ..model import ChannelOption, RrmWeights, SitePlan
from .problem import RrmProblem, RrmSolverError

_STALL = 10  # iterations without a new best plan before a restart
_RESTARTS = 150  # fruitless restarts in a row before giving up
_KICKED = 3  # radios that a restart moves at random
_TENURE = 10  # shortest time an abandoned option stays forbidden
_REPAIRERS = 4  # interferers considered when one radio loses too much
_SWAP_RADIOS = 8  # swaps are tried for this many of the costliest radios


@dataclass(frozen=True)
class HeuristicResult:
    """Best plan found. Costs are those of ``rrm.objective``.

    ``budget_stop`` says the deadline ended the search. Only a run without it is
    sure to be repeatable.
    """

    assignment: dict[str, ChannelOption]
    cost_milli: int
    greedy_cost_milli: int
    iterations: int
    budget_stop: bool


def solve_heuristic(
    site: SitePlan,
    now: datetime,
    weights: RrmWeights,
    *,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    isolation: IsolationTable | None = None,
    deadline: float | None = None,
    seed: int = 0,
) -> HeuristicResult:
    """Plan every radio of ``site``; never worse than a live plan that is still legal.

    ``deadline`` is a ``time.monotonic()`` value. The greedy plan is always
    completed, whatever the deadline. Raises ``RrmSolverError`` if no plan that
    satisfies every rule was found.
    """
    problem = RrmProblem(site, now, weights, model, isolation)
    found = search(problem, deadline, seed)
    return HeuristicResult(
        assignment=problem.assignment(found.plan),
        cost_milli=found.cost,
        greedy_cost_milli=found.greedy_cost,
        iterations=found.iterations,
        budget_stop=found.budget_stop,
    )


@dataclass(frozen=True)
class SearchResult:
    """``HeuristicResult`` in the numbering of the problem."""

    plan: list[int]
    cost: int
    greedy_cost: int
    iterations: int
    budget_stop: bool


def search(problem: RrmProblem, deadline: float | None, seed: int) -> SearchResult:
    """Greedy, then tabu search from the better of the greedy and the live plan."""
    state = _greedy(problem)
    greedy_cost = state.cost
    live = problem.live_plan()
    if (
        live is not None
        and problem.is_valid(live)
        and (state.excess > 0 or problem.cost(live) < state.cost)
    ):
        state.restore(live)
    return _tabu_search(state, deadline, random.Random(seed), greedy_cost)


class _OutOfTime(Exception):
    """Internal signal that the deadline has passed."""


class _State:
    """A plan with the cost of every possible move, updated per neighbor."""

    def __init__(self, problem: RrmProblem) -> None:
        self.problem = problem
        self.plan = [-1] * len(problem.ids)  # -1: not assigned yet
        # marginal[v][o]: what v costs with option o, all its neighbors included.
        self.marginal = [list(costs) for costs in problem.alone]
        # blocked[v][o]: how many chassis partners rule out option o.
        self.blocked = [[0] * len(costs) for costs in problem.alone]
        self.cost = 0
        self.losses = [0] * len(problem.ids)  # kept only under a loss limit
        self.excess = 0  # airtime lost beyond that limit, over all radios
        self.deadline: float | None = None  # set by the tabu search

    def check_time(self) -> None:
        """Raise ``_OutOfTime`` past the deadline.

        Called between the candidates of one move as well, because evaluating them
        all can take long. The state may then be halfway through a restart.
        """
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise _OutOfTime

    def assign(self, v: int, option: int) -> None:
        """Move ``v`` to ``option``, or place it if it has none."""
        problem, old = self.problem, self.plan[v]
        if problem.limit is not None:
            self.losses = self.losses_after(v, option)
            self.excess = self._excess(self.losses)
        self.cost += self.marginal[v][option] - (self.marginal[v][old] if old >= 0 else 0)
        for u in problem.neighbors[v]:
            # The innermost loop of the search: ``map`` is twice as fast as a loop.
            costs = map(add, self.marginal[u], problem.vector(u, v, option))
            if old >= 0:
                costs = map(sub, costs, problem.vector(u, v, old))
            self.marginal[u] = list(costs)
        for u in problem.partners[v]:
            for o in problem.forbidden(u, v, option):
                self.blocked[u][o] += 1
            if old >= 0:
                for o in problem.forbidden(u, v, old):
                    self.blocked[u][o] -= 1
        self.plan[v] = option

    def restore(self, plan: list[int]) -> None:
        for v, option in enumerate(plan):
            if self.plan[v] != option:
                self.check_time()
                self.assign(v, option)

    def losses_after(self, v: int, option: int) -> list[int]:
        """Airtime lost by each radio if ``v`` took ``option``."""
        problem, old = self.problem, self.plan[v]
        losses = list(self.losses)
        losses[v] = 0
        for u in problem.neighbors[v]:
            theirs = self.plan[u]
            if theirs < 0:
                continue
            losses[v] += problem.loss(u, theirs, v, option)
            losses[u] += problem.loss(v, option, u, theirs)
            if old >= 0:
                losses[u] -= problem.loss(v, old, u, theirs)
        return losses

    def excess_after(self, v: int, option: int) -> int:
        return 0 if self.problem.limit is None else self._excess(self.losses_after(v, option))

    def _excess(self, losses: list[int]) -> int:
        limit = self.problem.limit
        return 0 if limit is None else sum(loss - limit for loss in losses if loss > limit)


# --- Stage 1: greedy ------------------------------------------------------


def _greedy(problem: RrmProblem) -> _State:
    """Place radios one by one, first those with most to lose by waiting.

    That is the radio with the largest regret, the extra cost of its second-best
    option. Ties go to the radio with the most interference around it.
    """
    state = _State(problem)
    degree = [
        sum(
            problem.weights[pair].primary_milli[20] + problem.weights[pair].secondary_milli
            for u in problem.neighbors[v]
            for pair in ((u, v), (v, u))
        )
        for v in range(len(problem.ids))
    ]
    waiting = set(range(len(problem.ids)))
    options: dict[int, list[int]] = {}
    urgency: dict[int, tuple[int, int, int]] = {}
    # Placing a radio changes the options of its chassis and the costs of its neighbors.
    new_options, new_costs = set(waiting), set(waiting)
    while waiting:
        for v in sorted(new_options & waiting):
            options[v] = _placeable(state, v)
            if not options[v]:
                raise RrmSolverError(
                    f"no option of radio {problem.ids[v]!r} satisfies the chassis isolation rules"
                )
        for v in (new_options | new_costs) & waiting:
            costs = sorted([state.marginal[v][o] for o in options[v]])[:2]
            urgency[v] = costs[-1] - costs[0], degree[v], -v
        v = max(waiting, key=urgency.__getitem__)
        ranked = sorted(options[v], key=lambda o: (state.marginal[v][o], o))
        if problem.limit is not None:
            # Take the cheapest option within the limit, or else the least excess.
            best = min(
                range(len(ranked)), key=lambda i: (state.excess_after(v, ranked[i]), i)
            )
            state.assign(v, ranked[best])
        else:
            state.assign(v, ranked[0])
        waiting.remove(v)
        new_options, new_costs = set(problem.partners[v]), set(problem.neighbors[v])
    return state


def _placeable(state: _State, v: int) -> list[int]:
    """Options that no placed partner forbids and that leave the others a choice."""
    problem = state.problem
    free = [o for o, count in enumerate(state.blocked[v]) if not count]
    for u in problem.partners[v]:
        if state.plan[u] < 0:
            open_to_u = {o for o, count in enumerate(state.blocked[u]) if not count}
            free = [o for o in free if not open_to_u <= problem.forbidden(u, v, o)]
    return free


# --- Stage 2: tabu search -------------------------------------------------


def _tabu_search(
    state: _State, deadline: float | None, rng: random.Random, greedy_cost: int
) -> SearchResult:
    """Always take the best move that is not tabu, even uphill, and keep the best plan."""
    problem = state.problem
    best, best_rank = list(state.plan), (state.excess, state.cost)
    tabu_until = [[0] * len(costs) for costs in problem.alone]
    iteration = last_gain = restarts = 0
    budget_stop = False
    descending = True
    state.deadline = deadline
    try:
        while restarts < _RESTARTS:
            state.check_time()
            iteration += 1
            before = state.cost
            # Trades are slow to search, so only look for one on reaching the bottom.
            moves = _next_moves(
                state,
                tabu_until,
                iteration,
                None if best_rank[0] else best_rank[1],
                swaps=descending,
            )
            for v, option in moves:
                tabu_until[v][state.plan[v]] = iteration + _TENURE + rng.randrange(_TENURE)
                state.assign(v, option)
            descending = state.cost < before
            if (state.excess, state.cost) < best_rank:
                best, best_rank = list(state.plan), (state.excess, state.cost)
                last_gain, restarts = iteration, 0
            elif not moves or iteration - last_gain >= _STALL:
                restarts += 1
                last_gain = iteration
                _kick(state, best, rng)
                descending = True
    except _OutOfTime:
        budget_stop = True  # ``best`` is always a complete plan
    if best_rank[0] > 0:
        raise RrmSolverError(f"found no plan in which every radio loses at most {problem.limit}")
    return SearchResult(best, best_rank[1], greedy_cost, iteration, budget_stop)


def _kick(state: _State, best: list[int], rng: random.Random) -> None:
    """Return to the best plan and give a few radios near each other random options.

    The options are drawn from all that are allowed, not from the cheap ones:
    those mostly differ only in their primary, which leads straight back.
    """
    state.restore(best)
    center = rng.randrange(len(state.plan))
    nearby = [center, *state.problem.neighbors[center]]
    for _ in range(_KICKED):
        state.check_time()
        v = nearby[rng.randrange(len(nearby))]
        free = [o for o, blocked in enumerate(state.blocked[v]) if not blocked]
        state.assign(v, free[rng.randrange(len(free))])


def _next_moves(
    state: _State,
    tabu_until: list[list[int]],
    iteration: int,
    best_cost: int | None,
    *,
    swaps: bool,
) -> list[tuple[int, int]]:
    """One radio to move, or two that trade options. Empty if nothing is allowed."""
    if state.problem.limit is not None:
        return _next_limited_move(state, tabu_until, iteration, best_cost)
    # A tabu move is allowed only if it gives a new best plan (aspiration).
    to_beat = 0 if best_cost is None else best_cost - state.cost
    best_delta: int | None = None
    best_move = (-1, -1)
    for v, costs in enumerate(state.marginal):
        state.check_time()
        current = state.plan[v]
        base, tabu, blocked = costs[current], tabu_until[v], state.blocked[v]
        ceiling = None if best_delta is None else best_delta + base
        if ceiling is not None and min(costs) >= ceiling:
            continue
        for option, cost in enumerate(costs):
            if (
                (ceiling is None or cost < ceiling)
                and option != current
                and not blocked[option]
                and (tabu[option] < iteration or cost - base < to_beat)
            ):
                ceiling, best_move = cost, (v, option)
        if best_move[0] == v and ceiling is not None:
            best_delta = ceiling - base
    if best_delta is not None and best_delta < 0:
        return [best_move]
    if swaps:
        joint = _best_swap(state, tabu_until, iteration, to_beat) or _best_chassis_move(
            state, tabu_until, iteration, to_beat
        )
        if joint:
            return joint
    return [] if best_delta is None else [best_move]


def _best_swap(
    state: _State, tabu_until: list[list[int]], iteration: int, to_beat: int
) -> list[tuple[int, int]]:
    """The best improving trade of options between interfering radios."""
    best: tuple[int, int, int] | None = None
    for v in _costliest(state):
        for u in state.problem.neighbors[v]:
            state.check_time()
            trade = _trade(state, v, u)
            if trade is None:
                continue
            to_v, to_u, delta = trade
            allowed = delta < to_beat or (
                tabu_until[v][to_v] < iteration and tabu_until[u][to_u] < iteration
            )
            if delta < 0 and allowed and (best is None or (delta, v, u) < best):
                best = (delta, v, u)
    if best is None:
        return []
    _, v, u = best
    trade = _trade(state, v, u)
    assert trade is not None
    return [(v, trade[0]), (u, trade[1])]


def _best_chassis_move(
    state: _State, tabu_until: list[list[int]], iteration: int, to_beat: int
) -> list[tuple[int, int]]:
    """The best improving move of a radio together with the partner that blocks it.

    Radios of different bands never interfere, so the two cost changes just add up.
    """
    problem, plan = state.problem, state.plan
    best: tuple[int, int, int, int, int] | None = None
    for v in _costliest(state):
        costs, tabu = state.marginal[v], tabu_until[v]
        for u in problem.partners[v]:
            state.check_time()
            in_the_way = problem.forbidden(v, u, plan[u])
            # What v may take once u moves; of options that restrict u alike, the cheapest.
            cheapest: dict[frozenset[int], int] = {}
            for o in sorted(in_the_way):
                if state.blocked[v][o] == 1 and costs[o] < costs[plan[v]]:
                    rules = problem.forbidden(u, v, o)
                    if rules not in cheapest or costs[o] < costs[cheapest[rules]]:
                        cheapest[rules] = o
            if not cheapest:
                continue
            lifted = problem.forbidden(u, v, plan[v])
            open_to_u = [
                x
                for x, count in enumerate(state.blocked[u])
                if x != plan[u] and count == (x in lifted)
            ]
            open_to_u.sort(key=lambda x: (state.marginal[u][x], x))
            for rules, o in cheapest.items():
                x = next((x for x in open_to_u if x not in rules), None)
                if x is None:
                    continue
                delta = (
                    costs[o]
                    - costs[plan[v]]
                    + state.marginal[u][x]
                    - state.marginal[u][plan[u]]
                )
                allowed = delta < to_beat or (
                    tabu[o] < iteration and tabu_until[u][x] < iteration
                )
                if delta < 0 and allowed and (best is None or (delta, v, o, u, x) < best):
                    best = (delta, v, o, u, x)
    return [] if best is None else [(best[1], best[2]), (best[3], best[4])]


def _costliest(state: _State) -> list[int]:
    cost = [costs[o] for costs, o in zip(state.marginal, state.plan, strict=True)]
    return sorted(range(len(cost)), key=lambda v: (-cost[v], v))[:_SWAP_RADIOS]


def _trade(state: _State, v: int, u: int) -> tuple[int, int, int] | None:
    """Options after a trade and the cost change, or ``None`` if it is not possible."""
    problem, mine, theirs = state.problem, state.plan[v], state.plan[u]
    if problem.domains[v] is problem.domains[u]:
        to_v, to_u = theirs, mine
    else:
        options_v, options_u = problem.domains[v].options, problem.domains[u].options
        if options_u[theirs] not in options_v or options_v[mine] not in options_u:
            return None
        to_v = options_v.index(options_u[theirs])
        to_u = options_u.index(options_v[mine])
    if to_v == mine or state.blocked[v][to_v] or state.blocked[u][to_u]:
        return None  # nothing to trade, or a radio in the same chassis forbids it
    # Each marginal holds the pair's cost against the other's old option.
    before = problem.vector(v, u, theirs)
    delta = (
        state.marginal[v][to_v]
        - state.marginal[v][mine]
        - before[to_v]
        + before[mine]
        + state.marginal[u][to_u]
        - state.marginal[u][theirs]
        - problem.vector(u, v, mine)[to_u]
        + problem.vector(v, u, to_u)[to_v]
    )
    return to_v, to_u, delta


def _next_limited_move(
    state: _State, tabu_until: list[list[int]], iteration: int, best_cost: int | None
) -> list[tuple[int, int]]:
    """The cheapest move within the loss limit, or the one that repairs it most."""
    ranked = sorted(_allowed_moves(state, tabu_until, iteration, best_cost))
    if state.excess == 0:
        for _, v, option in ranked:
            state.check_time()
            if state.excess_after(v, option) == 0:
                return [(v, option)]
        return []
    if not ranked:
        return []
    repairs = []
    for delta, v, option in ranked:
        state.check_time()
        repairs.append((state.excess_after(v, option), delta, v, option))
    _, _, v, option = min(repairs)
    return [(v, option)]


def _allowed_moves(
    state: _State, tabu_until: list[list[int]], iteration: int, best_cost: int | None
) -> Iterator[tuple[int, int, int]]:
    to_beat = 0 if best_cost is None else best_cost - state.cost
    problem, limit = state.problem, state.problem.limit
    radios = set(range(len(state.plan)))
    if state.excess > 0 and limit is not None:
        # Repair the worst radio: move it, or one of those that cost it most.
        worst = max(radios, key=lambda v: (state.losses[v], -v))
        costly = sorted(
            problem.neighbors[worst],
            key=lambda u: (-problem.loss(u, state.plan[u], worst, state.plan[worst]), u),
        )
        radios = {worst, *costly[:_REPAIRERS]}
    for v in sorted(radios):
        state.check_time()
        current, costs = state.plan[v], state.marginal[v]
        for option, cost in enumerate(costs):
            delta = cost - costs[current]
            if (
                option != current
                and not state.blocked[v][option]
                and (tabu_until[v][option] < iteration or delta < to_beat)
            ):
                yield delta, v, option
