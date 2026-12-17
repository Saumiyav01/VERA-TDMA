"""Deterministic Kempe-chain refinement for TDMA colorings."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from time import monotonic

import networkx as nx

from ..core.delta import BlockedNodes, swap_is_valid
from ..core.indexed_graph import IndexedGraph, as_indexed
from .class_elimination import eliminate_indexed


@dataclass(frozen=True)
class KempeRefinementResult:
    """Refined coloring and details about attempted and accepted swaps.

    ``attempted_swaps`` is the sum of ``trivial_swaps`` (the component is a
    single node, so the swap just recolors it) and ``nontrivial_swaps`` (two or
    more nodes). A trivial swap can still enable a class elimination.

    The coloring has not been independently verified; that happens once, at the
    publication gate.
    """

    coloring: dict[str, int]
    slots_before: int
    slots_after: int
    attempted_swaps: int
    accepted_improvements: int
    budget_exhausted: bool = False
    trivial_swaps: int = 0
    nontrivial_swaps: int = 0


def kempe_refine(
    conflict_graph: "nx.Graph[str] | IndexedGraph",
    coloring: Mapping[str, int],
    *,
    deadline: float | None = None,
    lower_bound: int | None = None,
) -> KempeRefinementResult:
    """Use deterministic two-color component swaps to enable class reduction.

    Color pairs are considered in ascending numeric order and, for each pair,
    connected components by their smallest natural node identifier. Each
    component swap is attempted on its own and kept only if class elimination
    can then remove a slot.

    ``deadline`` (absolute ``time.monotonic()`` timestamp) behaves as in
    :func:`eliminate_classes`; on expiry the best coloring so far is returned
    with ``budget_exhausted=True``.

    ``lower_bound`` is a proven lower bound on the slot count, normally from
    :func:`~vera_tdma.bounds.frame_length_lower_bound`. Once the slot count
    reaches it no further reduction is possible, so the search stops. When it
    is omitted the search runs until no swap helps.
    """
    graph = as_indexed(conflict_graph)
    colors = graph.colors_from(coloring)
    slots_before = len(set(colors))
    trivial_swaps = nontrivial_swaps = accepted_improvements = 0
    budget_exhausted = False

    improved = True
    while improved and not budget_exhausted:
        improved = False
        slots = sorted(set(colors))
        if lower_bound is not None and len(slots) <= lower_bound:
            break
        if deadline is not None and monotonic() >= deadline:
            budget_exhausted = True  # preparing a round takes long on large networks
            break
        blocked = BlockedNodes(graph, colors)
        for first, second, component in _swaps(blocked.neighbors_by_color, colors, slots):
            if deadline is not None and monotonic() >= deadline:
                budget_exhausted = True
                break
            if len(component) == 1:
                trivial_swaps += 1
            else:
                nontrivial_swaps += 1
            if not blocked.swap_may_help(component, first, second):
                continue
            if not swap_is_valid(graph, colors, component, first, second):
                continue
            swapped = list(colors)
            for v in component:
                swapped[v] = second if colors[v] == first else first
            if len(set(swapped)) != len(slots):
                continue
            elimination = eliminate_indexed(graph, swapped, deadline)
            budget_exhausted = elimination.budget_exhausted
            if elimination.slot_counts:
                colors = elimination.colors
                accepted_improvements += 1
                improved = True
            if improved or budget_exhausted:
                break

    return KempeRefinementResult(
        coloring=graph.coloring_from(colors),
        slots_before=slots_before,
        slots_after=len(set(colors)),
        attempted_swaps=trivial_swaps + nontrivial_swaps,
        accepted_improvements=accepted_improvements,
        budget_exhausted=budget_exhausted,
        trivial_swaps=trivial_swaps,
        nontrivial_swaps=nontrivial_swaps,
    )


def _swaps(
    neighbors_by_color: Sequence[Mapping[int, Sequence[int]]],
    colors: Sequence[int],
    slots: Sequence[int],
) -> Iterator[tuple[int, int, set[int]]]:
    """Yield ``(first color, second color, component)`` in search order."""
    classes: dict[int, list[int]] = {slot: [] for slot in slots}
    for v, color in enumerate(colors):
        classes[color].append(v)
    for first, second in combinations(slots, 2):
        nodes = sorted(classes[first] + classes[second])
        for component in _kempe_components(neighbors_by_color, colors, nodes, first, second):
            yield first, second, component


def _kempe_components(
    neighbors_by_color: Sequence[Mapping[int, Sequence[int]]],
    colors: Sequence[int],
    nodes: Sequence[int],
    first: int,
    second: int,
) -> Iterator[set[int]]:
    """Yield the two-color components of ``nodes`` (ascending) by smallest node."""
    seen: set[int] = set()
    for start in nodes:
        if start in seen:
            continue
        component = {start}
        stack = [start]
        while stack:
            v = stack.pop()
            other = second if colors[v] == first else first
            for neighbor in neighbors_by_color[v].get(other, ()):
                if neighbor not in component:
                    component.add(neighbor)
                    stack.append(neighbor)
        seen |= component
        yield component
