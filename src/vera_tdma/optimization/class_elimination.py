"""Deterministic greedy class elimination for TDMA colorings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import monotonic

import networkx as nx

from ..core.indexed_graph import ConflictModel, IndexedGraph, as_indexed


@dataclass(frozen=True)
class ClassEliminationResult:
    """Optimized coloring and slot-count information.

    The coloring has not been independently verified; that happens once, at the
    publication gate.
    """

    coloring: dict[str, int]
    slots_before: int
    slots_after: int
    successful_eliminations: int
    slot_counts_after_reductions: tuple[int, ...]
    attempted_eliminations: int = 0
    budget_exhausted: bool = False


@dataclass(frozen=True)
class IndexedElimination:
    """Result of :func:`eliminate_indexed`."""

    colors: list[int]
    slot_counts: tuple[int, ...]
    attempts: int
    budget_exhausted: bool


def eliminate_classes(
    conflict_graph: "nx.Graph[str] | IndexedGraph",
    coloring: Mapping[str, int],
    *,
    deadline: float | None = None,
) -> ClassEliminationResult:
    """Try removing color classes without introducing a new slot.

    Candidate classes are attempted in ascending class size (smallest first),
    then ascending numeric color, until none can be removed. ``deadline`` is an
    absolute ``time.monotonic()`` timestamp; once passed, refinement stops and
    the best coloring so far is returned with ``budget_exhausted=True``.

    This is a heuristic improvement step and does not guarantee a globally
    minimum coloring.
    """
    graph = as_indexed(conflict_graph)
    colors = graph.colors_from(coloring)
    result = eliminate_indexed(graph, colors, deadline)
    return ClassEliminationResult(
        coloring=graph.coloring_from(result.colors),
        slots_before=len(set(colors)),
        slots_after=len(set(result.colors)),
        successful_eliminations=len(result.slot_counts),
        slot_counts_after_reductions=result.slot_counts,
        attempted_eliminations=result.attempts,
        budget_exhausted=result.budget_exhausted,
    )


def eliminate_indexed(
    model: ConflictModel, colors: Sequence[int], deadline: float | None = None
) -> IndexedElimination:
    """Class elimination on integer nodes. ``colors`` must be a valid coloring."""
    current = list(colors)
    slot_counts: list[int] = []
    attempts = 0
    accepted = bool(current)
    while accepted:
        accepted = False
        classes: dict[int, list[int]] = {}
        for v, color in enumerate(current):
            classes.setdefault(color, []).append(v)
        slots = sorted(classes)
        for color in sorted(slots, key=lambda slot: (len(classes[slot]), slot)):
            if deadline is not None and monotonic() >= deadline:
                return IndexedElimination(current, tuple(slot_counts), attempts, True)
            attempts += 1
            moves = _reassign_class(model, current, classes[color], color, slots)
            if moves is None:
                continue
            for v, slot in moves.items():
                current[v] = slot
            # Close the gap so that slots stay numbered 0, 1, 2, ...
            renumbered = {
                old: new for new, old in enumerate(slot for slot in slots if slot != color)
            }
            current = [renumbered[slot] for slot in current]
            slot_counts.append(len(slots) - 1)
            accepted = True
            break
    return IndexedElimination(current, tuple(slot_counts), attempts, False)


def _reassign_class(
    model: ConflictModel,
    colors: Sequence[int],
    class_nodes: Sequence[int],
    eliminated_color: int,
    slots: Sequence[int],
) -> dict[int, int] | None:
    """Move every node of a class to its lowest free slot, or return ``None``.

    Nodes of one class never conflict with each other, so each move is
    independent of the others and no search or backtracking is needed: the
    class can be removed exactly when every node has some free slot.
    """
    moves: dict[int, int] = {}
    for v in class_nodes:
        taken = {colors[neighbor] for neighbor in model.neighbors(v)}
        taken.add(eliminated_color)
        free = next((slot for slot in slots if slot not in taken), None)
        if free is None:
            return None
        moves[v] = free
    return moves
