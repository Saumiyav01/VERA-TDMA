"""Phase 1 foundations for VERA-TDMA."""

from .communication_graph import COMMUNICATION_RANGE_M, build_communication_graph
from .config import AppConfig, ConfigError, load_config
from .conflict_graph import build_conflict_graph
from .coordinates import (
    CoLocatedNodesWarning,
    CoordinateLoadError,
    Node,
    load_coordinates,
)
from .ordering import natural_sort_key, natural_sorted
from .verification import ScheduleViolation, VerificationResult, verify_schedule

__all__ = [
    "COMMUNICATION_RANGE_M",
    "AppConfig",
    "CoLocatedNodesWarning",
    "ConfigError",
    "CoordinateLoadError",
    "Node",
    "ScheduleViolation",
    "VerificationResult",
    "build_communication_graph",
    "build_conflict_graph",
    "load_config",
    "load_coordinates",
    "natural_sort_key",
    "natural_sorted",
    "verify_schedule",
]
