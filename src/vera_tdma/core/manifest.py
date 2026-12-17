"""Canonical run manifest: one SHA-256 binding everything that decides a run.

The manifest covers the exact coordinates, the resolved configuration and the
code version. It must be identical on every platform, so it holds only strings,
booleans, integers and ``None`` (never floats), and never uses ``hash()``.
"""

import dataclasses
import hashlib
import json
import subprocess
from collections.abc import Iterable
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..ordering import natural_sort_key
from ..rrm.channels import IsolationTable, load_table
from ..rrm.interference import InterferenceGraph, PathLossModel
from ..rrm.model import RrmWeights, SitePlan, utc
from .node import Node, exact_value

MANIFEST_SCHEMA = "vera-tdma-manifest/1"
RRM_MANIFEST_SCHEMA = "vera-rrm-manifest/1"

# File locations do not influence a schedule and differ between machines.
_UNHASHED_SECTIONS = ("paths",)


def canonical_sha256(value: Any) -> str:
    """SHA-256 of the canonical JSON form of ``value``."""
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def decimal_string(value: Fraction) -> str:
    """Write a fraction as a plain decimal: ``1.50``, ``15e-1`` -> ``"1.5"``.

    A value with no finite decimal expansion (impossible for loaded input) is
    written as ``numerator/denominator``.
    """
    rest, twos, fives = value.denominator, 0, 0
    while rest % 2 == 0:
        rest, twos = rest // 2, twos + 1
    while rest % 5 == 0:
        rest, fives = rest // 5, fives + 1
    if rest != 1:
        return f"{value.numerator}/{value.denominator}"
    places = max(twos, fives)
    digits = str(abs(value.numerator) * 10**places // value.denominator)
    sign = "-" if value < 0 else ""
    if places == 0:
        return sign + digits
    digits = digits.rjust(places + 1, "0")
    return f"{sign}{digits[:-places]}.{digits[-places:]}"


def build_manifest(
    nodes: Iterable[Node], config: AppConfig, *, cpsat_ran: bool = False
) -> dict[str, Any]:
    """Return the manifest of a run. ``config`` must hold the values really used."""
    return {
        "schema": MANIFEST_SCHEMA,
        "nodes": [
            [node.node_id, _exact_string(node.x_exact), _exact_string(node.y_exact)]
            for node in sorted(nodes, key=lambda node: natural_sort_key(node.node_id))
        ],
        "config": {
            section: {key: _portable(value) for key, value in values.items()}
            for section, values in dataclasses.asdict(config).items()
            if section not in _UNHASHED_SECTIONS
        },
        "package_version": _version("vera-tdma"),
        "git_sha": git_sha(),
        "ortools_version": _version("ortools") if cpsat_ran else None,
    }


def build_rrm_manifest(
    site: SitePlan,
    now: datetime,
    weights: RrmWeights,
    *,
    solver: str,
    budget_seconds: float,
    model: PathLossModel,
    isolation: IsolationTable,
) -> dict[str, Any]:
    """Return the manifest of an RRM run: everything that goes in, nothing that comes out.

    The clock can end a search early, so two runs with one manifest may still
    publish different plans. The result says when that happened. ``now`` must be
    UTC, so that one instant has a single spelling.
    """
    data = site.to_dict()
    interference = InterferenceGraph({}, model).metadata()
    rules = {"+".join(bands): dataclasses.asdict(rule) for bands, rule in isolation.rules.items()}
    return {
        "schema": RRM_MANIFEST_SCHEMA,
        "site_id": site.site_id,
        "site_sha256": canonical_sha256(data),
        "rssi_sha256": canonical_sha256(data["measured_rssi_qdbm"]),
        "now": utc(now, "now").isoformat(),
        "region": site.region,
        # A table's version is the hash of its content, so it cannot go stale.
        "tables_sha256": {
            "channels": canonical_sha256(load_table("channels", site.region)),
            "puncturing": canonical_sha256(load_table("puncturing", "80211be")),
            "interference_ramp": canonical_sha256(load_table("interference_ramp", "us")),
            "isolation": canonical_sha256(rules),
        },
        "isolation_sku": isolation.sku,
        "weights": weights.to_dict(),
        "weights_calibrated": False,
        "ramp_calibrated": interference["ramp_calibrated"],
        "interference": interference,
        "solver": {"name": solver, "budget_seconds": _portable(budget_seconds)},
        "package_version": _version("vera-tdma"),
        "git_sha": git_sha(),
        "ortools_version": _version("ortools") if solver == "cpsat" else None,
    }


def _exact_string(value: Fraction | None) -> str:
    if value is None:
        raise ValueError("node coordinates must be finite numbers")
    return decimal_string(value)


def _portable(value: Any) -> Any:
    """Make a setting canonical: 500 and 500.0 are the same range."""
    if value is None or isinstance(value, (bool, str)):
        return value
    exact = exact_value(value)
    if exact is None:
        raise TypeError(f"cannot put {type(value).__name__} in a manifest")
    return decimal_string(exact)


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def git_sha() -> str | None:
    """Commit of the running code, ``-dirty`` if the package was edited since.

    ``None`` when the package does not run from a git checkout, for example when
    it is installed in ``site-packages`` (even inside some other repository).
    """
    package = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=package,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=10,
        ).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", "__init__.py")
        commit = git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--", ".") else "")
    except (OSError, subprocess.SubprocessError):
        return None
