"""Loaders for coordinate files, RSSI matrices and RRM site files.

Coordinates are parsed as ``Decimal`` and kept as exact fractions next to their
float values, so binary rounding never changes what the user wrote.
"""

import csv
import json
import math
import warnings
from collections import defaultdict
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml

from ..core.node import Node, exact_value
from ..ordering import natural_sort_key
from ..rrm.channels import IsolationTable, parse_isolation_table
from ..rrm.model import SitePlan


class CoordinateLoadError(ValueError):
    """Raised when a coordinate file is malformed or contains invalid nodes."""


class SiteLoadError(ValueError):
    """Raised when a site, RSSI or isolation file is malformed."""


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


# Received power outside this range is a unit mix-up, not a measurement.
PLAUSIBLE_RSSI_DBM = (-150, 30)


def load_rssi_matrix(path: str | Path) -> dict[tuple[str, str], int]:
    """Load neighbor reports as ``{(source, receiver): quarter-dBm}``.

    The unit is always named in the file, because ``-82`` could be either:

    * JSON: ``{"unit": "dbm", "rssi": {source: {receiver: value}}}``, where the
      unit is ``dbm`` or ``qdbm``;
    * CSV (file names ending in ``.csv``): the header ``source,receiver,rssi_dbm``
      or ``source,receiver,rssi_qdbm``.

    Values in dBm may have decimals and go to the nearest quarter-dBm, halves to
    the stronger side. Values in quarter-dBm must be integers.
    """
    rssi_path = Path(path)
    try:
        if rssi_path.suffix.lower() == ".csv":
            unit, rows = _read_rssi_csv(rssi_path)
        else:
            unit, rows = _read_rssi_json(rssi_path)
        matrix: dict[tuple[str, str], int] = {}
        for source, receiver, value in rows:
            for radio_id in (source, receiver):
                if not radio_id or radio_id != radio_id.strip():
                    raise SiteLoadError(f"invalid radio identifier {radio_id!r}")
            if source == receiver:
                raise SiteLoadError(f"radio {source!r} cannot report itself")
            if (source, receiver) in matrix:
                raise SiteLoadError(f"duplicate entry for {source!r} heard by {receiver!r}")
            matrix[source, receiver] = _quarter_dbm(value, unit)
        return matrix
    except (OSError, ValueError, InvalidOperation, RecursionError, csv.Error) as exc:
        raise SiteLoadError(f"could not load RSSI matrix '{rssi_path}': {exc}") from exc


def load_site_plan(path: str | Path) -> SitePlan:
    """Load a site file in the JSON form of :meth:`SitePlan.to_json`."""
    site_path = Path(path)
    try:
        with site_path.open("r", encoding="utf-8-sig") as site_file:
            return SitePlan.from_dict(json.load(site_file, object_pairs_hook=_unique_keys))
    except (OSError, ValueError, RecursionError) as exc:
        raise SiteLoadError(f"could not load site file '{site_path}': {exc}") from exc


def load_isolation_file(path: str | Path) -> IsolationTable:
    """Load a chassis isolation table in the format of ``isolation_default.yaml``."""
    table_path = Path(path)
    try:
        data = yaml.safe_load(table_path.read_text(encoding="utf-8-sig"))
        return parse_isolation_table(table_path.stem, data)
    except KeyError as exc:
        raise SiteLoadError(f"isolation table '{table_path}' lacks the entry {exc}") from exc
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        RecursionError,
        yaml.YAMLError,
    ) as exc:
        raise SiteLoadError(f"could not load isolation table '{table_path}': {exc}") from exc


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise SiteLoadError("an object repeats a key")
    return result


def _read_rssi_json(path: Path) -> tuple[str, list[tuple[str, str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as rssi_file:
        data = json.load(rssi_file, object_pairs_hook=_unique_keys, parse_float=Decimal)
    if not isinstance(data, dict) or set(data) != {"unit", "rssi"}:
        raise SiteLoadError("the file must be an object with exactly unit and rssi")
    if data["unit"] not in ("dbm", "qdbm"):
        raise SiteLoadError("unit must be 'dbm' or 'qdbm'")
    table = data["rssi"]
    if not isinstance(table, dict) or not all(isinstance(row, dict) for row in table.values()):
        raise SiteLoadError("rssi must map each source to an object of receivers")
    return data["unit"], [
        (source, receiver, value)
        for source, row in table.items()
        for receiver, value in row.items()
    ]


def _read_rssi_csv(path: Path) -> tuple[str, list[tuple[str, str, Any]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as rssi_file:
        reader = csv.reader(rssi_file)
        header = next(reader, [])
        if header not in (
            ["source", "receiver", "rssi_dbm"],
            ["source", "receiver", "rssi_qdbm"],
        ):
            raise SiteLoadError(
                "CSV header must be source,receiver,rssi_dbm or source,receiver,rssi_qdbm"
            )
        rows: list[tuple[str, str, Any]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != 3:
                raise SiteLoadError(f"invalid CSV row at line {reader.line_num}")
            rows.append((row[0], row[1], Decimal(row[2])))
    return header[2].removeprefix("rssi_"), rows


def _quarter_dbm(value: Any, unit: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise SiteLoadError(f"RSSI {value!r} is not a number")
    exact = Decimal(value)
    low, high = PLAUSIBLE_RSSI_DBM
    scale = 4 if unit == "dbm" else 1
    if not exact.is_finite() or not low * 4 <= exact * scale <= high * 4:
        raise SiteLoadError(f"RSSI {value} {unit} is outside {low} to {high} dBm")
    if unit == "qdbm" and exact != exact.to_integral_value():
        raise SiteLoadError(f"RSSI {value} qdbm must be an integer")
    return int((exact * scale + Decimal("0.5")).to_integral_value(ROUND_FLOOR))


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
