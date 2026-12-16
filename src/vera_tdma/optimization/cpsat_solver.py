"""Exact minimum-slot coloring with OR-Tools CP-SAT (the ``cpsat`` extra).

Starting from a valid schedule, the solver repeatedly asks CP-SAT for one that
uses fewer slots. Each answer either improves the schedule or proves that the
current one is optimal, so a claim of optimality always rests on a proof.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from time import perf_counter
from typing import Any

import networkx as nx

from ..bounds import greedy_clique
from ..core.indexed_graph import IndexedGraph, as_indexed
from ..scheduling.dsatur import dsatur_indexed

STATUS_OPTIMAL = "OPTIMAL"  # proven minimum
STATUS_FEASIBLE = "FEASIBLE"  # out of time with a better schedule, not proven minimal
STATUS_BUDGET_STOP = "BUDGET_STOP"  # out of time without improving the schedule


class CpsatUnavailableError(ImportError):
    """OR-Tools is not installed."""


@dataclass(frozen=True)
class CpsatResult:
    """Best schedule found and what was proven about it."""

    coloring: dict[str, int]
    slots_before: int
    slots_after: int
    proven_lower_bound: int
    status: str
    branches: int
    runtime_seconds: float
    ortools_version: str

    @property
    def is_optimal(self) -> bool:
        return self.status == STATUS_OPTIMAL

    @property
    def gap(self) -> int:
        """Slots between the schedule and the proven bound; zero when optimal."""
        return self.slots_after - self.proven_lower_bound


def cpsat_available() -> bool:
    """Whether OR-Tools can be imported."""
    return _load_cp_model() is not None


def solve_cpsat(
    conflict_graph: "nx.Graph[str] | IndexedGraph",
    *,
    coloring: Mapping[str, int] | None = None,
    lower_bound: int = 0,
    time_limit_seconds: float = 10.0,
    deterministic: bool = True,
    random_seed: int = 0,
) -> CpsatResult:
    """Minimize the slot count, starting from ``coloring`` (default: DSATUR).

    ``lower_bound`` is a bound proven elsewhere; a clique of the conflict graph
    is always used as well. ``time_limit_seconds`` covers the whole call. When
    it expires the result says so and is never reported as optimal.

    ``deterministic`` runs a single worker with a fixed seed, which gives the
    same result on every run of one OR-Tools build and platform. Reaching the
    time limit is the exception, because where the clock stops a search varies.
    """
    started = perf_counter()
    if not time_limit_seconds > 0:
        raise ValueError("time_limit_seconds must be greater than zero")
    cp_model = _load_cp_model()
    if cp_model is None:
        raise CpsatUnavailableError(
            "the CP-SAT backend needs OR-Tools: pip install 'vera-tdma[cpsat]'"
        )

    graph = as_indexed(conflict_graph)
    colors = dsatur_indexed(graph) if coloring is None else graph.colors_from(coloring)
    colors = _compact(colors)
    slots_before = len(set(colors))
    clique = [graph.ids.index_of(node_id) for node_id in greedy_clique(graph)[0]]
    proven = max(lower_bound, len(clique))
    if proven > slots_before:
        raise ValueError("lower_bound exceeds the slot count of a valid coloring")

    solver = cp_model.CpSolver()
    solver.parameters.random_seed = random_seed
    if deterministic:
        solver.parameters.num_search_workers = 1
    cliques = _clique_cover(graph) if proven < slots_before else []
    branches = 0
    while (slots := len(set(colors))) > proven:
        model, choice = _build_model(cp_model, graph.num_nodes, cliques, clique, slots - 1)
        remaining = time_limit_seconds - (perf_counter() - started)
        if remaining <= 0:
            break
        solver.parameters.max_time_in_seconds = remaining
        answer = solver.Solve(model)
        branches += solver.NumBranches()
        if answer == cp_model.INFEASIBLE:
            proven = slots
        elif answer in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            colors = _compact(
                [next(c for c, var in enumerate(row) if solver.Value(var)) for row in choice]
            )
            if not all(graph.is_valid_move(colors, v, c) for v, c in enumerate(colors)):
                raise RuntimeError("CP-SAT returned a schedule with a conflict")
        elif answer == cp_model.UNKNOWN:
            break
        else:
            raise RuntimeError(f"CP-SAT failed with status {solver.StatusName(answer)}")

    slots_after = len(set(colors))
    if slots_after == proven:
        status = STATUS_OPTIMAL
    else:
        status = STATUS_FEASIBLE if slots_after < slots_before else STATUS_BUDGET_STOP
    return CpsatResult(
        coloring=graph.coloring_from(colors),
        slots_before=slots_before,
        slots_after=slots_after,
        proven_lower_bound=proven,
        status=status,
        branches=branches,
        runtime_seconds=perf_counter() - started,
        ortools_version=metadata.version("ortools"),
    )


def _load_cp_model() -> Any:
    """The ``cp_model`` module, or ``None``. Imported on demand because it is slow."""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    return cp_model


def _build_model(
    cp_model: Any,
    num_nodes: int,
    cliques: Sequence[Sequence[int]],
    fixed_clique: Sequence[int],
    slots: int,
) -> tuple[Any, list[list[Any]]]:
    """Ask for any conflict-free schedule with at most ``slots`` slots."""
    model = cp_model.CpModel()
    choice = [[model.NewBoolVar("") for _ in range(slots)] for _ in range(num_nodes)]
    for row in choice:
        model.AddExactlyOne(row)
    for members in cliques:
        for slot in range(slots):
            model.AddAtMostOne(choice[v][slot] for v in members)
    # Slots are interchangeable and clique members all differ, so fixing their
    # slots loses no solution and removes most of the symmetry.
    for slot, v in enumerate(fixed_clique):
        model.Add(choice[v][slot] == 1)
    return model, choice


def _clique_cover(graph: IndexedGraph) -> list[list[int]]:
    """Cliques that together contain every conflict edge.

    One "at most one" per clique replaces one per edge: a smaller model with
    the same solutions and stronger propagation.
    """
    neighbors = [set(adjacent) for adjacent in graph.adjacency]
    uncovered = [{u for u in adjacent if u > v} for v, adjacent in enumerate(neighbors)]
    cover: list[list[int]] = []
    for v in range(graph.num_nodes):
        while uncovered[v]:
            clique = [v]
            candidates = uncovered[v]
            while candidates:
                u = min(candidates)
                clique.append(u)
                candidates = candidates & neighbors[u]
            cover.append(clique)
            for position, first in enumerate(clique):
                uncovered[first].difference_update(clique[position + 1 :])
    return cover


def _compact(colors: Sequence[int]) -> list[int]:
    """Renumber colors to ``0..k-1``, keeping their order."""
    rank = {color: i for i, color in enumerate(sorted(set(colors)))}
    return [rank[color] for color in colors]
