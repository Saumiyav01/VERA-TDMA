"""The verifier's geometry: integers only, sharing no code with the scheduler.

Decimal inputs arrive as ``(numerator, denominator)`` pairs. Multiplying all of
them by one common denominator turns coordinates and range into integers, so
every comparison of squared distances is exact.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

Ratio = tuple[int, int]
Pair = tuple[int, int]


@dataclass(frozen=True)
class ExactGeometry:
    """Links and Distance-2 conflicts between nodes ``0..n-1``."""

    links: tuple[Pair, ...]  # within range, ascending, i < j
    receivers: dict[Pair, int]  # two-hop pair -> its lowest shared neighbor
    conflicts: tuple[Pair, ...]  # links and two-hop pairs, ascending, i < j


def derive_geometry(
    positions: Sequence[tuple[Ratio, Ratio]], range_m: Ratio, inclusive: bool
) -> ExactGeometry:
    """Rebuild every conflict from positions. Costs O(n^2) range decisions."""
    links = _links(positions, range_m, inclusive)
    # Links are ascending, so every neighbor list is ascending as well.
    neighbors: list[list[int]] = [[] for _ in positions]
    for i, j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
    receivers: dict[Pair, int] = {}
    for i in range(len(positions)):
        for middle in neighbors[i]:
            for j in neighbors[middle]:
                if i < j:
                    receivers.setdefault((i, j), middle)
    return ExactGeometry(
        links=tuple(links),
        receivers=receivers,
        conflicts=tuple(sorted(receivers.keys() | set(links))),
    )


def _links(
    positions: Sequence[tuple[Ratio, Ratio]], range_m: Ratio, inclusive: bool
) -> list[Pair]:
    scale = math.lcm(
        range_m[1], *(axis[1] for position in positions for axis in position)
    )
    xs = [x[0] * (scale // x[1]) for x, _ in positions]
    ys = [y[0] * (scale // y[1]) for _, y in positions]
    limit = range_m[0] * (scale // range_m[1])
    limit_squared = limit * limit
    links: list[Pair] = []
    for i in range(len(positions)):
        x, y = xs[i], ys[i]
        for j in range(i + 1, len(positions)):
            dx = xs[j] - x
            if dx > limit or -dx > limit:
                continue  # already too far apart along one axis
            dy = ys[j] - y
            distance_squared = dx * dx + dy * dy
            if distance_squared < limit_squared or (
                inclusive and distance_squared == limit_squared
            ):
                links.append((i, j))
    return links
