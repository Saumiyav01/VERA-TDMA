"""Construction of the geographic communication graph."""

import math
from collections.abc import Iterable

import networkx as nx

from .coordinates import Node
from .ordering import natural_sort_key
from .tdma.geometry import is_candidate, within_range

COMMUNICATION_RANGE_M = 500.0


def build_communication_graph(
    nodes: Iterable[Node],
    communication_range_m: float = COMMUNICATION_RANGE_M,
    inclusive: bool = True,
) -> nx.Graph:
    """Build an undirected graph using inclusive Euclidean range in meters.

    Pass ``inclusive=False`` to treat a distance of exactly the range as out of
    range. The range policy is recorded in ``graph.graph`` so downstream stages
    verify with the same policy.
    """
    if isinstance(communication_range_m, bool) or not isinstance(
        communication_range_m, (int, float)
    ):
        # Every invalid range raises ValueError; callers and tests rely on it.
        raise ValueError(  # noqa: TRY004
            "communication_range_m must be a finite non-negative number"
        )
    if not math.isfinite(communication_range_m) or communication_range_m < 0:
        raise ValueError("communication_range_m must be a finite non-negative number")

    ordered_nodes = sorted(nodes, key=lambda node: natural_sort_key(node.node_id))
    identifiers: set[str] = set()
    for node in ordered_nodes:
        if node.node_id in identifiers:
            raise ValueError(f"duplicate node identifier: {node.node_id!r}")
        identifiers.add(node.node_id)
        if not math.isfinite(node.x_m) or not math.isfinite(node.y_m):
            raise ValueError(f"coordinates for node {node.node_id!r} must be finite")

    graph = nx.Graph()
    graph.graph["communication_range_m"] = float(communication_range_m)
    graph.graph["inclusive_range"] = bool(inclusive)
    for node in ordered_nodes:
        graph.add_node(
            node.node_id,
            x_m=node.x_m,
            y_m=node.y_m,
            x_exact=node.x_exact,
            y_exact=node.y_exact,
            coordinates_m=node.coordinates_m,
        )

    for index, first in enumerate(ordered_nodes):
        for second in ordered_nodes[index + 1 :]:
            if is_candidate(first, second, communication_range_m) and within_range(
                first, second, communication_range_m, inclusive
            ):
                dx = first.x_m - second.x_m
                dy = first.y_m - second.y_m
                graph.add_edge(
                    first.node_id,
                    second.node_id,
                    distance_m=math.sqrt(dx * dx + dy * dy),
                )
    return graph
