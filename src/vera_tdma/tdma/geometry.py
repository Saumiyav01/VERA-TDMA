"""Exact range decisions for the scheduler.

The verifier implements the same rule separately, in integer arithmetic (see
``verification``), so the two can check each other.
"""

import math
from collections.abc import Iterator, Sequence
from typing import Any

from ..core.node import Node, exact_value

cKDTree: Any = None
try:
    import scipy.spatial

    cKDTree = scipy.spatial.cKDTree
except ImportError:
    pass  # candidate_pairs scans all pairs instead


def within_range(
    first: Node,
    second: Node,
    communication_range_m: float,
    inclusive: bool = True,
) -> bool:
    """Decide ``distance <= range`` (``<`` when not inclusive) in exact arithmetic."""
    limit = exact_value(communication_range_m)
    if (
        limit is None
        or first.x_exact is None
        or first.y_exact is None
        or second.x_exact is None
        or second.y_exact is None
    ):
        raise ValueError("coordinates and communication range must be finite numbers")
    dx = first.x_exact - second.x_exact
    dy = first.y_exact - second.y_exact
    distance_squared = dx * dx + dy * dy
    return distance_squared <= limit * limit if inclusive else distance_squared < limit * limit


def candidate_pairs(
    nodes: Sequence[Node], communication_range_m: float
) -> Iterator[tuple[int, int]]:
    """Yield index pairs ``i < j`` that might be in range, in ascending order.

    This never decides a link: every pair it leaves out is certainly out of
    range, and ``within_range`` must be asked about the others. The search
    radius is ``R * (1 + 1e-6)`` plus an allowance for the rounding of large
    coordinates, which together exceed the worst-case float error.

    A KD-tree is used when SciPy is installed (the ``fast`` extra); otherwise
    all pairs are scanned. Both give the same links.
    """
    largest = max((max(abs(node.x_m), abs(node.y_m)) for node in nodes), default=0.0)
    radius = communication_range_m * (1 + 1e-6) + 1e-14 * largest
    # The tree squares distances, so extreme values are left to the scan.
    if cKDTree is not None and radius > 1e-100 and max(largest, radius) < 1e100:
        tree = cKDTree([(node.x_m, node.y_m) for node in nodes])
        yield from sorted(tree.query_pairs(radius))
        return
    for i, first in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            distance = math.hypot(first.x_m - nodes[j].x_m, first.y_m - nodes[j].y_m)
            if not distance > radius:
                yield i, j
