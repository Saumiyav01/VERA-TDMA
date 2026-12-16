"""Deterministic DSATUR initial coloring for conflict graphs."""

from collections.abc import Mapping
from heapq import heapify, heappop, heappush
from typing import Any

import networkx as nx

from ..core.indexed_graph import ConflictModel, IndexedGraph, as_indexed


def dsatur_color(conflict_graph: "nx.Graph[str] | IndexedGraph") -> tuple[dict[str, int], int]:
    """Color a conflict graph with deterministic DSATUR.

    Nodes are selected by descending saturation degree, descending graph
    degree, then ascending natural node identifier. The smallest available
    color is assigned. This greedy coloring is feasible but is not guaranteed
    to be minimum.
    """
    graph = as_indexed(conflict_graph)
    coloring = graph.coloring_from(dsatur_indexed(graph))
    validate_coloring(graph, coloring)
    return coloring, len(set(coloring.values()))


def dsatur_indexed(model: ConflictModel) -> list[int]:
    """DSATUR on integer nodes in O((n + m) log n); index order breaks ties.

    ``buckets[s]`` is a heap of nodes that reached saturation ``s``, ordered by
    descending degree and then index. A node is pushed again whenever its
    saturation grows, and its older entries are skipped when they surface, so
    there are at most ``n + 2m`` entries in total.
    """
    n = model.num_nodes
    colors = [-1] * n
    neighbor_colors: list[set[int]] = [set() for _ in range(n)]
    degrees = [len(model.neighbors(v)) for v in range(n)]
    buckets: list[list[tuple[int, int]]] = [[(-degrees[v], v) for v in range(n)]]
    heapify(buckets[0])
    top = 0  # no bucket above this one holds a current entry
    remaining = n
    while remaining:
        while not buckets[top]:
            top -= 1
        _, selected = heappop(buckets[top])
        if colors[selected] >= 0 or len(neighbor_colors[selected]) != top:
            continue  # outdated entry
        color = 0
        while color in neighbor_colors[selected]:
            color += 1
        colors[selected] = color
        remaining -= 1
        for neighbor in model.neighbors(selected):
            seen = neighbor_colors[neighbor]
            if colors[neighbor] >= 0 or color in seen:
                continue
            seen.add(color)
            saturation = len(seen)
            if saturation == len(buckets):
                buckets.append([])
            heappush(buckets[saturation], (-degrees[neighbor], neighbor))
            top = max(top, saturation)
    return colors


def validate_coloring(
    conflict_graph: "nx.Graph[str] | IndexedGraph", colors: Mapping[str, Any]
) -> None:
    """Raise ValueError if a coloring is incomplete, invalid, or non-contiguous."""
    graph = as_indexed(conflict_graph)
    if len(colors) != graph.num_nodes or any(i not in colors for i in graph.ids.ids):
        raise ValueError("color mapping must contain every graph node exactly once")
    values = [colors[node_id] for node_id in graph.ids.ids]
    if any(type(color) is not int or color < 0 for color in values):
        raise ValueError("colors must be non-negative integers")
    used_colors = set(values)
    if used_colors != set(range(len(used_colors))):
        raise ValueError("colors must be contiguous starting from zero")
    for v, color in enumerate(values):
        for neighbor in graph.neighbors(v):
            if values[neighbor] == color:
                first, second = graph.ids.id_of(v), graph.ids.id_of(neighbor)
                raise ValueError(f"conflicting nodes {first!r} and {second!r} share a color")
