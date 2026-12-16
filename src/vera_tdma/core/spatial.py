"""Fast search for nearby nodes. It only narrows a search and decides nothing."""

import math
from collections.abc import Iterator, Sequence
from typing import Any

from .node import Node

cKDTree: Any = None
try:
    import scipy.spatial

    cKDTree = scipy.spatial.cKDTree
except ImportError:
    pass  # candidate_pairs scans all pairs instead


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
