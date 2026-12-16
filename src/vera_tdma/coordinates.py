"""Compatibility re-exports; see ``core.node`` and ``io.loaders``."""

from .core.node import Node
from .io.loaders import (
    MAX_PLAUSIBLE_COORDINATE_M,
    CoLocatedNodesWarning,
    CoordinateLoadError,
    ImplausibleCoordinateWarning,
    load_coordinates,
    make_node,
    warn_for_implausible_coordinates,
)

__all__ = [
    "MAX_PLAUSIBLE_COORDINATE_M",
    "CoLocatedNodesWarning",
    "CoordinateLoadError",
    "ImplausibleCoordinateWarning",
    "Node",
    "load_coordinates",
    "make_node",
    "warn_for_implausible_coordinates",
]
