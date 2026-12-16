"""Exact range decisions for the scheduler.

The verifier implements the same rule separately, in integer arithmetic (see
``verification``), so the two can check each other.
"""

import math

from ..core.node import Node, exact_value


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


def is_candidate(first: Node, second: Node, communication_range_m: float) -> bool:
    """Cheaply rule out pairs that are certainly out of range.

    This never decides a link: ``True`` only means ``within_range`` must be
    asked. The slack exceeds the worst-case float error of the distance (a few
    units of 2**-53 relative to the coordinates), so no in-range pair is lost,
    whatever the size of the coordinates.
    """
    magnitude = abs(first.x_m) + abs(second.x_m) + abs(first.y_m) + abs(second.y_m)
    slack = 1e-6 * communication_range_m + 1e-15 * magnitude
    distance = math.hypot(first.x_m - second.x_m, first.y_m - second.y_m)
    return not distance > communication_range_m + slack
