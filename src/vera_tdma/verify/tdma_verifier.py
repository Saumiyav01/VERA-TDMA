"""Independent verification of TDMA colorings from node coordinates."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from typing import Any

import networkx as nx

from ..coordinates import Node
from ..core.ids import IdIndex
from .geometry_exact import ExactGeometry, Pair, Ratio, derive_geometry


@dataclass(frozen=True)
class ScheduleViolation:
    """One invalid schedule property discovered by the independent verifier."""

    node_1: str | None
    node_2: str | None
    color_1: Any
    color_2: Any
    conflict_type: str
    distance_m: float | None = None
    path: tuple[str, ...] | None = None
    message: str = ""


@dataclass(frozen=True)
class VerificationResult:
    """Summary and detailed violations from schedule verification."""

    number_of_nodes: int
    direct_conflicts_checked: int
    two_hop_conflicts_checked: int
    violations: tuple[ScheduleViolation, ...]
    coordinates_unchanged: bool

    @property
    def valid(self) -> bool:
        return not self.violations

    @property
    def number_of_violations(self) -> int:
        return len(self.violations)


def verify_schedule(
    nodes: Iterable[Node],
    colors: Mapping[str, Any],
    communication_range: float = 500.0,
    inclusive_range: bool = True,
    scheduler_edges: Iterable[tuple[str, str]] | None = None,
) -> VerificationResult:
    """Independently verify a coloring using only the input node coordinates.

    The conflicts are rebuilt from the decimal coordinates with integer
    arithmetic (``geometry_exact``), following the same inclusive/strict policy
    as the scheduler but in separate code.

    Three-way check: the rebuilt conflicts must equal ``networkx.power(G, 2)``
    and, when ``scheduler_edges`` is given, the conflict edges the scheduler
    worked with. Any difference in either direction is a violation, even if the
    coloring itself happens to be conflict-free. The pipeline always passes
    ``scheduler_edges``.
    """
    violations: list[ScheduleViolation] = []
    node_list = list(nodes)
    coordinate_snapshot = [_node_state(node) for node in node_list]

    range_value = _finite_float(communication_range)
    if range_value is None or range_value < 0:
        violations.append(
            ScheduleViolation(
                None,
                None,
                None,
                None,
                "invalid_range",
                message="communication_range must be a finite non-negative number",
            )
        )
        return VerificationResult(len(node_list), 0, 0, tuple(violations), True)

    if not isinstance(colors, Mapping):
        violations.append(
            ScheduleViolation(
                None, None, None, None, "invalid_color_mapping",
                message="colors must be a mapping from node IDs to integer colors",
            )
        )
        return VerificationResult(len(node_list), 0, 0, tuple(violations), True)

    node_by_id: dict[str, Node] = {}
    position_by_id: dict[str, tuple[Ratio, Ratio]] = {}
    for node in node_list:
        node_id = getattr(node, "node_id", None)
        x_m = getattr(node, "x_m", None)
        y_m = getattr(node, "y_m", None)
        if not isinstance(node_id, str) or not node_id.strip():
            violations.append(
                ScheduleViolation(
                    node_id if isinstance(node_id, str) else None,
                    None,
                    colors.get(node_id) if isinstance(node_id, str) else None,
                    None,
                    "invalid_node",
                    message="node identifier must be a non-empty string",
                )
            )
            continue
        if node_id in node_by_id:
            violations.append(
                ScheduleViolation(
                    node_id,
                    None,
                    colors.get(node_id),
                    None,
                    "duplicate_node",
                    message=f"duplicate input node identifier {node_id!r}",
                )
            )
            continue
        x_value = _finite_float(x_m)
        y_value = _finite_float(y_m)
        x_ratio = _exact_ratio(x_value, getattr(node, "x_exact", None))
        y_ratio = _exact_ratio(y_value, getattr(node, "y_exact", None))
        if x_value is None or y_value is None or x_ratio is None or y_ratio is None:
            violations.append(
                ScheduleViolation(
                    node_id,
                    None,
                    colors.get(node_id),
                    None,
                    "invalid_coordinates",
                    message=f"coordinates for node {node_id!r} must be finite numbers",
                )
            )
            continue
        node_by_id[node_id] = node
        position_by_id[node_id] = (x_ratio, y_ratio)

    index = IdIndex(node_by_id)
    node_ids = index.ids
    valid_color_ids: set[str] = set()

    for node_id in (node_id for node_id in node_ids if node_id not in colors):
        violations.append(
            ScheduleViolation(
                node_id,
                None,
                None,
                None,
                "missing_color",
                message=f"node {node_id!r} has no assigned color",
            )
        )
    for node_id in _ordered_keys(key for key in colors if key not in index):
        violations.append(
            ScheduleViolation(
                node_id if isinstance(node_id, str) else None,
                None,
                colors[node_id],
                None,
                "unexpected_node",
                message=f"color mapping contains unknown node {node_id!r}",
            )
        )
    for node_id in node_ids:
        if node_id not in colors:
            continue
        color = colors[node_id]
        if type(color) is not int or color < 0:
            violations.append(
                ScheduleViolation(
                    node_id,
                    None,
                    color,
                    None,
                    "invalid_color",
                    message=f"color for node {node_id!r} must be a non-negative integer",
                )
            )
        else:
            valid_color_ids.add(node_id)

    geometry, power_pairs = _cached_geometry(
        tuple(position_by_id[node_id] for node_id in node_ids),
        Decimal(repr(range_value)).as_integer_ratio(),
        bool(inclusive_range),
    )
    if geometry.conflicts != power_pairs:
        violations.append(
            _mismatch("networkx.power(G, 2)", geometry.conflicts, power_pairs)
        )
    if scheduler_edges is not None:
        scheduler_pairs, unknown = _index_pairs(scheduler_edges, index)
        if unknown or geometry.conflicts != scheduler_pairs:
            violations.append(
                _mismatch(
                    "the scheduler's conflict graph",
                    geometry.conflicts,
                    scheduler_pairs,
                    unknown,
                )
            )

    links = set(geometry.links)
    for pair in geometry.conflicts:
        first_id, second_id = index.id_of(pair[0]), index.id_of(pair[1])
        if first_id not in valid_color_ids or second_id not in valid_color_ids:
            continue
        color_1 = colors[first_id]
        color_2 = colors[second_id]
        if color_1 != color_2:
            continue
        direct = pair in links
        receiver = geometry.receivers.get(pair)
        path = (
            (first_id, index.id_of(receiver), second_id)
            if receiver is not None
            else (first_id, second_id)
        )
        conflict_type = (
            "direct_and_two_hop"
            if direct and receiver is not None
            else "direct"
            if direct
            else "two_hop"
        )
        violations.append(
            ScheduleViolation(
                first_id,
                second_id,
                color_1,
                color_2,
                conflict_type,
                distance_m=(
                    _distance_for_report(node_by_id[first_id], node_by_id[second_id])
                    if direct
                    else None
                ),
                path=path,
                message=f"conflicting nodes {first_id!r} and {second_id!r} share color {color_1}",
            )
        )

    coordinates_unchanged = coordinate_snapshot == [_node_state(node) for node in node_list]
    if not coordinates_unchanged:
        violations.append(
            ScheduleViolation(
                None,
                None,
                None,
                None,
                "coordinates_modified",
                message="input node coordinates changed during verification",
            )
        )

    return VerificationResult(
        len(node_list),
        len(geometry.links),
        len(geometry.receivers),
        tuple(violations),
        coordinates_unchanged,
    )


def _node_state(node: Any) -> tuple[Any, ...]:
    return (
        getattr(node, "node_id", None),
        getattr(node, "x_m", None),
        getattr(node, "y_m", None),
        getattr(node, "x_exact", None),
        getattr(node, "y_exact", None),
    )


@lru_cache(maxsize=8)
def _cached_geometry(
    positions: tuple[tuple[Ratio, Ratio], ...], range_m: Ratio, inclusive: bool
) -> tuple[ExactGeometry, tuple[Pair, ...]]:
    """Exact geometry and the library's square graph, both as sorted index pairs.

    A pure function of its arguments, so verifying the baseline and then the
    optimized schedule derives the geometry only once.
    """
    geometry = derive_geometry(positions, range_m, inclusive)
    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(range(len(positions)))
    graph.add_edges_from(geometry.links)
    power = nx.power(graph, 2)
    return geometry, tuple(sorted((min(edge), max(edge)) for edge in power.edges))


def _index_pairs(
    edges: Iterable[tuple[str, str]], index: IdIndex
) -> tuple[tuple[Pair, ...], int]:
    """Edges as sorted index pairs, and how many name a node outside the input."""
    pairs: set[Pair] = set()
    unknown = 0
    for first, second in edges:
        if first not in index or second not in index:
            unknown += 1
            continue
        i, j = index.index_of(first), index.index_of(second)
        pairs.add((min(i, j), max(i, j)))
    return tuple(sorted(pairs)), unknown


def _mismatch(
    other_name: str, expected: tuple[Pair, ...], other: tuple[Pair, ...], unknown: int = 0
) -> ScheduleViolation:
    missing = len(set(expected) - set(other))
    extra = len(set(other) - set(expected)) + unknown
    return ScheduleViolation(
        None,
        None,
        None,
        None,
        "crosscheck_mismatch",
        message=(
            f"verifier conflict set disagrees with {other_name}: "
            f"{missing} missing and {extra} extra pair(s)"
        ),
    )


def _distance_for_report(first: Node, second: Node) -> float:
    """Approximate distance shown to the user; it decides nothing."""
    return math.hypot(first.x_m - second.x_m, first.y_m - second.y_m)


def verify_matrix_consistency(
    rows: Mapping[Any, Mapping[str, Any]],
    node_order: Iterable[str],
    node_to_slot: Mapping[str, Any],
) -> tuple[ScheduleViolation, ...]:
    """Check the Slot x Node Boolean matrix against the node-to-slot mapping.

    Requires ``M[s(v)][v] == 1`` and ``M[k][v] == 0`` for every ``k != s(v)``,
    only 0/1 entries, one row per used slot, and no slot index outside the rows.
    """
    problems: list[ScheduleViolation] = []
    ordered = list(node_order)
    row_keys = {str(key): key for key in rows}
    used_slots = {slot for slot in node_to_slot.values()}
    for node_id in ordered:
        slot = node_to_slot.get(node_id)
        if type(slot) is not int or slot < 0:
            problems.append(
                ScheduleViolation(node_id, None, slot, None, "invalid_slot_index",
                                  message=f"node {node_id!r} has invalid slot index {slot!r}")
            )
            continue
        if str(slot) not in row_keys:
            problems.append(
                ScheduleViolation(node_id, None, slot, None, "matrix_mismatch",
                                  message=f"matrix has no row for slot {slot} of node {node_id!r}")
            )
    for key, row in rows.items():
        if str(key) not in {str(slot) for slot in used_slots}:
            problems.append(
                ScheduleViolation(None, None, None, None, "matrix_mismatch",
                                  message=f"matrix row {key!r} matches no assigned slot")
            )
        for node_id in ordered:
            value = row.get(node_id)
            if type(value) is not int or value not in (0, 1):
                problems.append(
                    ScheduleViolation(node_id, None, value, None, "matrix_mismatch",
                                      message=f"matrix entry [{key}][{node_id}] must be 0 or 1")
                )
                continue
            expected = int(str(node_to_slot.get(node_id)) == str(key))
            if value != expected:
                problems.append(
                    ScheduleViolation(node_id, None, key, node_to_slot.get(node_id),
                                      "matrix_mismatch",
                                      message=(
                                          f"matrix entry [{key}][{node_id}] is {value} but the "
                                          f"node-to-slot mapping says slot {node_to_slot.get(node_id)}"
                                      ))
                )
    return tuple(problems)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def _exact_ratio(value: float | None, exact: Any) -> tuple[int, int] | None:
    """Return the exact coordinate as ``(numerator, denominator)``.

    Without an exact value the float stands for the decimal it prints as. An
    exact value that contradicts the float is rejected (``None``).
    """
    if value is None:
        return None
    if exact is None:
        return Decimal(repr(value)).as_integer_ratio()
    if not isinstance(exact, Fraction) or exact.numerator / exact.denominator != value:
        return None
    return exact.numerator, exact.denominator


def _ordered_keys(keys: Iterable[Any]) -> list[Any]:
    """Strings in natural order, then any other keys by type and representation."""
    found = list(keys)
    strings = IdIndex(key for key in found if isinstance(key, str)).ids
    others = [key for key in found if not isinstance(key, str)]
    return [*strings, *sorted(others, key=lambda key: (type(key).__name__, repr(key)))]
