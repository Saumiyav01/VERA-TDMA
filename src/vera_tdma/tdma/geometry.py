"""Exact range decisions for the scheduler.

The verifier implements the same rule separately, in integer arithmetic (see
``verification``), so the two can check each other.
"""

from ..core.node import Node, exact_value
from ..core.spatial import candidate_pairs

__all__ = ["candidate_pairs", "within_range"]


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
