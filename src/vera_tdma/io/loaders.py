"""The single coordinate loader for JSON and CSV files.

Coordinates are parsed as ``Decimal`` and kept as exact fractions next to their
float values, so binary rounding never changes what the user wrote.
"""

import csv
import json
import math
import warnings
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..core.node import Node, exact_value
from ..ordering import natural_sort_key


class CoordinateLoadError(ValueError):
    """Raised when a coordinate file is malformed or contains invalid nodes."""


class CoLocatedNodesWarning(UserWarning):
    """Warns that distinct nodes have identical coordinates."""


class ImplausibleCoordinateWarning(UserWarning):
    """Warns that a coordinate is implausibly large for a planar layout in meters."""


MAX_PLAUSIBLE_COORDINATE_M = 1e7

# A value such as 1e-999999999 is tiny as text but needs a billion digits as a
# fraction, so absurd precision is rejected instead of exhausting memory.
MAX_DECIMAL_PLACES = 1000


def load_coordinates(path: str | Path, file_format: str | None = None) -> list[Node]:
    """Load nodes from JSON or CSV and return them in natural identifier order.

    JSON maps each node ID to ``[x, y]`` or ``{"x": ..., "y": ...}``. CSV has
    the header ``node_id,x_coordinate,y_coordinate``. A UTF-8 byte order mark is
    accepted. Co-located nodes and implausibly large coordinates emit warnings.
    """
    coordinate_path = Path(path)
    selected_format = (file_format or coordinate_path.suffix.lstrip(".")).lower()
    if selected_format not in {"json", "csv"}:
        raise CoordinateLoadError("coordinate format must be 'json' or 'csv'")

    is_csv = selected_format == "csv"
    try:
        records = _read_csv(coordinate_path) if is_csv else _read_json(coordinate_path)
    except CoordinateLoadError:
        raise
    except OSError as exc:
        raise CoordinateLoadError(
            f"could not read coordinate file '{coordinate_path}': {exc}"
        ) from exc
    except (ValueError, InvalidOperation, RecursionError, csv.Error) as exc:
        raise CoordinateLoadError(
            f"could not parse {selected_format.upper()} input '{coordinate_path}': {exc}"
        ) from exc

    nodes = [
        make_node(node_id, coordinates, allow_numeric_strings=is_csv)
        for node_id, coordinates in records
    ]
    identifiers: set[str] = set()
    for node in nodes:
        if node.node_id in identifiers:
            raise CoordinateLoadError(f"duplicate node identifier: {node.node_id!r}")
        identifiers.add(node.node_id)
    nodes.sort(key=lambda node: natural_sort_key(node.node_id))
    _warn_for_colocated_nodes(nodes)
    warn_for_implausible_coordinates(nodes)
    return nodes


def load_cli_coordinates(path: str | Path) -> list[Node]:
    """Load CLI input: JSON unless the file name ends in ``.csv``; never empty."""
    file_format = "csv" if Path(path).suffix.lower() == ".csv" else "json"
    nodes = load_coordinates(path, file_format)
    if not nodes:
        raise CoordinateLoadError("input must contain at least one node")
    return nodes


def _read_json(path: Path) -> list[tuple[str, Any]]:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise CoordinateLoadError(f"duplicate node identifier in JSON: {key!r}")
            result[key] = value
        return result

    with path.open("r", encoding="utf-8-sig") as coordinate_file:
        data = json.load(
            coordinate_file, object_pairs_hook=unique_object, parse_float=Decimal
        )
    if not isinstance(data, dict):
        raise CoordinateLoadError(
            "input JSON must be an object mapping node IDs to coordinates"
        )
    return list(data.items())


def _read_csv(path: Path) -> list[tuple[str, Any]]:
    expected_header = ["node_id", "x_coordinate", "y_coordinate"]
    records: list[tuple[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as coordinate_file:
        reader = csv.DictReader(coordinate_file)
        if reader.fieldnames != expected_header:
            raise CoordinateLoadError(
                "CSV header must be exactly: node_id,x_coordinate,y_coordinate"
            )
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise CoordinateLoadError(f"invalid CSV row at line {line_number}")
            records.append((row["node_id"], (row["x_coordinate"], row["y_coordinate"])))
    return records


def make_node(node_id: Any, coordinates: Any, *, allow_numeric_strings: bool = False) -> Node:
    """Validate one ``[x, y]`` pair or ``{"x", "y"}`` mapping and return a :class:`Node`."""
    if not isinstance(node_id, str) or not node_id.strip():
        raise CoordinateLoadError("node identifiers must be non-empty strings")
    if node_id != node_id.strip():
        raise CoordinateLoadError(
            f"node identifier {node_id!r} must not have leading or trailing whitespace"
        )
    if isinstance(coordinates, dict):
        if set(coordinates) != {"x", "y"}:
            raise CoordinateLoadError(
                f"coordinates for node {node_id!r} must contain exactly x and y fields"
            )
        coordinates = (coordinates["x"], coordinates["y"])
    if not isinstance(coordinates, (list, tuple)):
        raise CoordinateLoadError(
            f"coordinates for node {node_id!r} must be an [x, y] pair "
            "or an object with x and y fields"
        )
    if len(coordinates) != 2:
        raise CoordinateLoadError(
            f"coordinates for node {node_id!r} must contain exactly two values"
        )
    x_m, x_exact = _coordinate_number(coordinates[0], node_id, "x", allow_numeric_strings)
    y_m, y_exact = _coordinate_number(coordinates[1], node_id, "y", allow_numeric_strings)
    return Node(node_id, x_m, y_m, x_exact, y_exact)


def _coordinate_number(
    value: Any, node_id: str, axis: str, allow_numeric_strings: bool
) -> tuple[float, Fraction]:
    """Return the float and the exact value of one coordinate."""
    label = f"{axis} coordinate for node {node_id!r}"
    not_finite = CoordinateLoadError(f"{label} must be a finite number")
    accepted = (int, float, Decimal, str) if allow_numeric_strings else (int, float, Decimal)
    if isinstance(value, bool) or not isinstance(value, accepted):
        raise not_finite
    try:
        if isinstance(value, str):
            value = Decimal(value)
        number = float(value)
    except (ValueError, OverflowError, InvalidOperation) as exc:
        raise not_finite from exc
    if not math.isfinite(number):
        raise not_finite
    if isinstance(value, Decimal):
        exponent = value.as_tuple().exponent
        if value and isinstance(exponent, int) and exponent < -MAX_DECIMAL_PLACES:
            raise CoordinateLoadError(
                f"{label} must not have more than {MAX_DECIMAL_PLACES} decimal places"
            )
        return number, Fraction(value) if value else Fraction(0)
    exact = exact_value(value)
    if exact is None:
        raise not_finite
    return number, exact


def warn_for_implausible_coordinates(nodes: list[Node]) -> None:
    """Warn about coordinates beyond ``MAX_PLAUSIBLE_COORDINATE_M`` meters."""
    for node in nodes:
        if max(abs(node.x_m), abs(node.y_m)) > MAX_PLAUSIBLE_COORDINATE_M:
            warnings.warn(
                f"node {node.node_id!r} has an implausibly large coordinate "
                f"{node.coordinates_m} meters; it will be isolated from other nodes",
                ImplausibleCoordinateWarning,
                stacklevel=3,
            )


def _warn_for_colocated_nodes(nodes: list[Node]) -> None:
    groups: dict[tuple[Any, Any], list[Node]] = defaultdict(list)
    for node in nodes:
        groups[node.x_exact, node.y_exact].append(node)
    for group in groups.values():
        if len(group) > 1:
            identifiers = ", ".join(node.node_id for node in group)
            warnings.warn(
                f"nodes {identifiers} share coordinates {group[0].coordinates_m} meters",
                CoLocatedNodesWarning,
                stacklevel=3,
            )
