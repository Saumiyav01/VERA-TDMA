"""Conflict graphs on integer nodes, free of coordinates and NetworkX attributes."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import networkx as nx

from .ids import IdIndex


class ConflictModel(Protocol):
    """All that a scheduling algorithm may know about a network."""

    @property
    def num_nodes(self) -> int: ...

    def neighbors(self, v: int) -> Sequence[int]:
        """Nodes that must not share a slot with ``v``, in ascending order."""
        ...

    def is_valid_move(self, colors: Sequence[int], v: int, color: int) -> bool:
        """Whether ``v`` could take ``color`` while every other node stays put."""
        ...


@dataclass(frozen=True)
class IndexedGraph:
    """A :class:`ConflictModel` with sorted integer adjacency and the ID map."""

    ids: IdIndex
    adjacency: tuple[tuple[int, ...], ...]

    @classmethod
    def from_edges(
        cls, node_ids: Iterable[str], edges: Iterable[tuple[str, str]]
    ) -> "IndexedGraph":
        ids = IdIndex(node_ids)
        neighbors: list[set[int]] = [set() for _ in range(len(ids))]
        for first, second in edges:
            u, v = ids.index_of(first), ids.index_of(second)
            if u == v:
                raise ValueError("conflict_graph must not contain self-loops")
            neighbors[u].add(v)
            neighbors[v].add(u)
        return cls(ids, tuple(tuple(sorted(items)) for items in neighbors))

    @property
    def num_nodes(self) -> int:
        return len(self.adjacency)

    def neighbors(self, v: int) -> tuple[int, ...]:
        return self.adjacency[v]

    def is_valid_move(self, colors: Sequence[int], v: int, color: int) -> bool:
        return all(colors[neighbor] != color for neighbor in self.adjacency[v])

    def edges(self) -> Iterator[tuple[str, str]]:
        """Every edge once, as node IDs."""
        for v, neighbors in enumerate(self.adjacency):
            for neighbor in neighbors:
                if v < neighbor:
                    yield self.ids.id_of(v), self.ids.id_of(neighbor)

    def colors_from(self, coloring: Mapping[str, Any]) -> list[int]:
        """Convert a complete, conflict-free ``ID -> color`` mapping to a list."""
        if len(coloring) != self.num_nodes or any(i not in coloring for i in self.ids.ids):
            raise ValueError("coloring must contain exactly one entry for every graph node")
        colors = [coloring[node_id] for node_id in self.ids.ids]
        if any(type(color) is not int or color < 0 for color in colors):
            raise ValueError("colors must be non-negative integers")
        if not all(self.is_valid_move(colors, v, color) for v, color in enumerate(colors)):
            raise ValueError("initial coloring is invalid for the conflict graph")
        return colors

    def coloring_from(self, colors: Sequence[int]) -> dict[str, int]:
        """Convert a color list back to an ``ID -> color`` mapping in natural order."""
        return dict(zip(self.ids.ids, colors, strict=True))


def as_indexed(conflict_graph: "nx.Graph[str] | IndexedGraph") -> IndexedGraph:
    """Accept either representation; only IDs and edges are read from NetworkX."""
    if isinstance(conflict_graph, IndexedGraph):
        return conflict_graph
    if not isinstance(conflict_graph, nx.Graph):
        raise TypeError("conflict_graph must be a NetworkX graph")
    if conflict_graph.is_directed() or conflict_graph.is_multigraph():
        raise ValueError("conflict_graph must be an undirected simple graph")
    if any(not isinstance(node, str) for node in conflict_graph.nodes):
        raise ValueError("conflict graph node identifiers must be strings")
    return IndexedGraph.from_edges(conflict_graph.nodes, conflict_graph.edges)
