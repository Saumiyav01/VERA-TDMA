"""Typed, immutable inputs and outputs of the RRM planner.

Powers are integers in quarter-dBm (``qdbm``) and subchannels are 20 MHz channel
numbers within their band, so every threshold and rule is checked exactly.
Constructors validate, and JSON round-trips to an equal object.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, Literal, TypeVar, get_args

from ..ordering import natural_sort_key

Band = Literal["2g4", "5g", "6g"]
WidthMhz = Literal[20, 40, 80, 160, 320]
PowerMode = Literal["LPI", "SP", "NA"]
PlanStatus = Literal["PUBLISHED", "PUBLISHED_BASELINE", "WITHHELD"]

BANDS: tuple[Band, ...] = get_args(Band)
OptionSortKey = tuple[str, int, int, tuple[int, ...], tuple[int, ...], str]

# ``Self`` would need Python 3.11 or a new dependency.
_T = TypeVar("_T", bound="_Record")


class _Record:
    """JSON conversion shared by the models."""

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready data in a deterministic order."""
        raise NotImplementedError

    @classmethod
    def from_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:  # noqa: PYI019
        """Rebuild an object; unknown, missing and invalid fields raise ``ValueError``."""
        raise NotImplementedError

    def to_json(self) -> str:
        """Canonical JSON: equal objects give identical text on every platform."""
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @classmethod
    def from_json(cls: type[_T], text: str) -> _T:  # noqa: PYI019
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class ChannelOption(_Record):
    """One way to configure a radio: a bonding block, its primary and any puncturing.

    ``subchannels`` is the whole block, including ``punctured`` members, so its
    size always matches ``width_mhz``.
    """

    band: Band
    width_mhz: WidthMhz
    subchannels: frozenset[int]
    primary: int
    punctured: frozenset[int] = frozenset()
    dfs: bool = False
    power_mode: PowerMode = "NA"

    def __post_init__(self) -> None:
        _one_of(self.band, BANDS, "band")
        _integer(self.width_mhz, "width_mhz")
        _one_of(self.width_mhz, get_args(WidthMhz), "width_mhz")
        _one_of(self.power_mode, get_args(PowerMode), "power_mode")
        _integer(self.primary, "primary")
        _integer_set(self.subchannels, "subchannels")
        _integer_set(self.punctured, "punctured")
        _boolean(self.dfs, "dfs")
        if len(self.subchannels) != self.width_mhz // 20:
            raise ValueError("subchannels must hold exactly width_mhz / 20 entries")
        if self.primary not in self.subchannels:
            raise ValueError("primary must be one of the subchannels")
        if self.primary in self.punctured:
            raise ValueError("primary must not be punctured")
        if not self.punctured < self.subchannels:
            raise ValueError("punctured must be a proper subset of subchannels")

    @property
    def sort_key(self) -> OptionSortKey:
        return (
            self.band,
            self.width_mhz,
            self.primary,
            tuple(sorted(self.subchannels)),
            tuple(sorted(self.punctured)),
            self.power_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band,
            "width_mhz": self.width_mhz,
            "subchannels": sorted(self.subchannels),
            "primary": self.primary,
            "punctured": sorted(self.punctured),
            "dfs": self.dfs,
            "power_mode": self.power_mode,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChannelOption":
        values = _known_fields(cls, data)
        _convert(values, "subchannels", _set_from_json)
        _convert(values, "punctured", _set_from_json)
        return cls(**values)


@dataclass(frozen=True)
class AfcGrant(_Record):
    """Standard-power permission from an AFC system, valid before ``expires_at``."""

    subchannels: frozenset[int]
    max_eirp_qdbm: int
    expires_at: datetime

    def __post_init__(self) -> None:
        _integer_set(self.subchannels, "subchannels")
        if not self.subchannels:
            raise ValueError("subchannels must not be empty")
        _integer(self.max_eirp_qdbm, "max_eirp_qdbm")
        _set(self, "expires_at", utc(self.expires_at, "expires_at"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "subchannels": sorted(self.subchannels),
            "max_eirp_qdbm": self.max_eirp_qdbm,
            "expires_at": self.expires_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AfcGrant":
        values = _known_fields(cls, data)
        _convert(values, "subchannels", _set_from_json)
        _convert(values, "expires_at", _datetime_from_json)
        return cls(**values)


@dataclass(frozen=True)
class Radio(_Record):
    """One radio of an access point. ``ap_id`` names the chassis it sits in."""

    radio_id: str
    ap_id: str
    band: Band
    eirp_qdbm: int
    duty_cycle_milli: int = 1000
    can_puncture: bool = False
    live_option: ChannelOption | None = None
    afc: tuple[AfcGrant, ...] = ()
    client_victim_qdbm: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.radio_id, "radio_id")
        _identifier(self.ap_id, "ap_id")
        _one_of(self.band, BANDS, "band")
        _integer(self.eirp_qdbm, "eirp_qdbm")
        _integer(self.duty_cycle_milli, "duty_cycle_milli")
        if not 0 <= self.duty_cycle_milli <= 1000:
            raise ValueError("duty_cycle_milli must be between 0 and 1000")
        _boolean(self.can_puncture, "can_puncture")
        if self.live_option is not None:
            _instance(self.live_option, ChannelOption, "live_option")
            if self.live_option.band != self.band:
                raise ValueError("live_option must be in the radio's band")
        _tuple_of(self.afc, AfcGrant, "afc")
        _optional_integer(self.client_victim_qdbm, "client_victim_qdbm")

    def to_dict(self) -> dict[str, Any]:
        return {
            "radio_id": self.radio_id,
            "ap_id": self.ap_id,
            "band": self.band,
            "eirp_qdbm": self.eirp_qdbm,
            "duty_cycle_milli": self.duty_cycle_milli,
            "can_puncture": self.can_puncture,
            "live_option": None if self.live_option is None else self.live_option.to_dict(),
            "afc": [grant.to_dict() for grant in self.afc],
            "client_victim_qdbm": self.client_victim_qdbm,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Radio":
        values = _known_fields(cls, data)
        if values.get("live_option") is not None:
            values["live_option"] = ChannelOption.from_dict(values["live_option"])
        _convert(values, "afc", lambda v, n: tuple(map(AfcGrant.from_dict, _list(v, n))))
        return cls(**values)


@dataclass(frozen=True)
class SitePlan(_Record):
    """Everything the planner is told about a site.

    ``measured_rssi_qdbm[(u, v)]`` is the power of radio ``u`` as heard by radio
    ``v``; it need not be symmetric. ``dfs_non_occupancy_until`` maps a 5 GHz
    subchannel to the end of its radar non-occupancy period. Radios are kept in
    natural ID order, so input order never matters.

    ``ap_coordinates_m`` optionally places APs at ``(x_m, y_m, floor)``. It is
    left out of the JSON when empty.
    """

    site_id: str
    region: str
    radios: tuple[Radio, ...]
    measured_rssi_qdbm: Mapping[tuple[str, str], int] = field(default_factory=dict)
    dfs_non_occupancy_until: Mapping[int, datetime] = field(default_factory=dict)
    sku: str = "default"
    ap_coordinates_m: Mapping[str, tuple[float, float, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.site_id, "site_id")
        _identifier(self.region, "region")
        _identifier(self.sku, "sku")
        _tuple_of(self.radios, Radio, "radios")
        if len({radio.radio_id for radio in self.radios}) != len(self.radios):
            raise ValueError("radio_id values must be unique")
        ordered = sorted(self.radios, key=lambda radio: natural_sort_key(radio.radio_id))
        _set(self, "radios", tuple(ordered))

        rssi = _mapping(self.measured_rssi_qdbm, "measured_rssi_qdbm")
        for pair, value in rssi.items():
            if not isinstance(pair, tuple) or len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("measured_rssi_qdbm keys must be pairs of different radios")
            for radio_id in pair:
                _identifier(radio_id, "measured_rssi_qdbm radio")
            _integer(value, "measured_rssi_qdbm value")
        _set(self, "measured_rssi_qdbm", MappingProxyType(rssi))

        blocked = _mapping(self.dfs_non_occupancy_until, "dfs_non_occupancy_until")
        for subchannel, until in blocked.items():
            _integer(subchannel, "dfs_non_occupancy_until key")
            blocked[subchannel] = utc(until, "dfs_non_occupancy_until value")
        _set(self, "dfs_non_occupancy_until", MappingProxyType(blocked))

        places = _mapping(self.ap_coordinates_m, "ap_coordinates_m")
        for ap_id, place in places.items():
            _identifier(ap_id, "ap_coordinates_m key")
            if not isinstance(place, tuple) or len(place) != 3:
                raise ValueError("ap_coordinates_m values must be (x_m, y_m, floor)")
            x, y, floor = place
            _integer(floor, "floor")
            places[ap_id] = (_meters(x), _meters(y), floor)
        _set(self, "ap_coordinates_m", MappingProxyType(places))

    def to_dict(self) -> dict[str, Any]:
        rssi: dict[str, dict[str, int]] = {}
        for (source, target), value in sorted(self.measured_rssi_qdbm.items()):
            rssi.setdefault(source, {})[target] = value
        data: dict[str, Any] = {
            "site_id": self.site_id,
            "region": self.region,
            "radios": [radio.to_dict() for radio in self.radios],
            "measured_rssi_qdbm": rssi,  # {source: {target: value}}
            "dfs_non_occupancy_until": {
                str(subchannel): until.isoformat()
                for subchannel, until in sorted(self.dfs_non_occupancy_until.items())
            },
            "sku": self.sku,
        }
        if self.ap_coordinates_m:
            data["ap_coordinates_m"] = {
                ap_id: list(place) for ap_id, place in sorted(self.ap_coordinates_m.items())
            }
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SitePlan":
        values = _known_fields(cls, data)
        _convert(values, "radios", lambda v, n: tuple(map(Radio.from_dict, _list(v, n))))
        _convert(
            values,
            "measured_rssi_qdbm",
            lambda v, n: {
                (source, target): value
                for source, row in _mapping(v, n).items()
                for target, value in _mapping(row, n).items()
            },
        )
        _convert(
            values,
            "dfs_non_occupancy_until",
            lambda v, n: {
                _subchannel_from_json(key, n): _datetime_from_json(until, n)
                for key, until in _mapping(v, n).items()
            },
        )
        _convert(
            values,
            "ap_coordinates_m",
            lambda v, n: {
                ap_id: tuple(_list(place, n)) for ap_id, place in _mapping(v, n).items()
            },
        )
        return cls(**values)


@dataclass(frozen=True)
class Violation(_Record):
    """A broken rule, named by a stable machine-readable ``code``."""

    code: str
    radio_id: str
    message: str
    details: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.code, "code")
        _identifier(self.radio_id, "radio_id")
        _instance(self.message, str, "message")
        details = _mapping(self.details, "details")
        for key, value in details.items():
            _instance(key, str, "details key")
            _instance(value, str, "details value")
        _set(self, "details", MappingProxyType(details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "radio_id": self.radio_id,
            "message": self.message,
            "details": dict(sorted(self.details.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Violation":
        return cls(**_known_fields(cls, data))


@dataclass(frozen=True)
class PlanResult(_Record):
    """Outcome of a planning run. Costs are in milli 20 MHz-equivalent airtime.

    ``cost_milli`` and ``live_cost_milli`` are the verifier's exact costs.
    ``heuristic_cost_milli`` and ``proven_bound_milli`` are in the solver's own,
    more cautious cost, and ``None`` if no solver produced them.
    """

    status: PlanStatus
    assignment: Mapping[str, ChannelOption]
    cost_milli: int
    live_cost_milli: int | None
    heuristic_cost_milli: int | None
    proven_bound_milli: int | None
    manifest_sha256: str
    violations: tuple[Violation, ...]

    def __post_init__(self) -> None:
        _one_of(self.status, get_args(PlanStatus), "status")
        assignment = _mapping(self.assignment, "assignment")
        for radio_id, option in assignment.items():
            _identifier(radio_id, "assignment key")
            _instance(option, ChannelOption, "assignment value")
        _set(self, "assignment", MappingProxyType(assignment))
        _integer(self.cost_milli, "cost_milli")
        _optional_integer(self.live_cost_milli, "live_cost_milli")
        _optional_integer(self.heuristic_cost_milli, "heuristic_cost_milli")
        _optional_integer(self.proven_bound_milli, "proven_bound_milli")
        _identifier(self.manifest_sha256, "manifest_sha256")
        _tuple_of(self.violations, Violation, "violations")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "assignment": {
                radio_id: option.to_dict() for radio_id, option in sorted(self.assignment.items())
            },
            "cost_milli": self.cost_milli,
            "live_cost_milli": self.live_cost_milli,
            "heuristic_cost_milli": self.heuristic_cost_milli,
            "proven_bound_milli": self.proven_bound_milli,
            "manifest_sha256": self.manifest_sha256,
            "violations": [violation.to_dict() for violation in self.violations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanResult":
        values = _known_fields(cls, data)
        _convert(
            values,
            "assignment",
            lambda v, n: {
                key: ChannelOption.from_dict(option) for key, option in _mapping(v, n).items()
            },
        )
        _convert(
            values, "violations", lambda v, n: tuple(map(Violation.from_dict, _list(v, n)))
        )
        return cls(**values)


# How far both radios of a Co-SR pair may cut their power: 3, 6 or 9 dB.
COSR_STEPS_QDB = (12, 24, 36)


@dataclass(frozen=True)
class TxopSlot(_Record):
    """A share of the airtime in which all the named radios may transmit."""

    share_milli: int
    radio_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _integer(self.share_milli, "share_milli")
        _tuple_of(self.radio_ids, str, "radio_ids")

    def to_dict(self) -> dict[str, Any]:
        return {"share_milli": self.share_milli, "radio_ids": list(self.radio_ids)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TxopSlot":
        values = _known_fields(cls, data)
        _convert(values, "radio_ids", lambda v, n: tuple(_list(v, n)))
        return cls(**values)


@dataclass(frozen=True)
class TxopGroup(_Record):
    """Co-TDMA: radios with one primary channel that take turns instead of contending."""

    band: Band
    primary: int
    slots: tuple[TxopSlot, ...]

    def __post_init__(self) -> None:
        _one_of(self.band, BANDS, "band")
        _integer(self.primary, "primary")
        _tuple_of(self.slots, TxopSlot, "slots")

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band,
            "primary": self.primary,
            "slots": [slot.to_dict() for slot in self.slots],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TxopGroup":
        values = _known_fields(cls, data)
        _convert(values, "slots", lambda v, n: tuple(map(TxopSlot.from_dict, _list(v, n))))
        return cls(**values)


@dataclass(frozen=True)
class CosrPair(_Record):
    """Co-SR: two radios that may transmit at once if both cut power by ``step_qdb``."""

    first: str
    second: str
    step_qdb: int

    def __post_init__(self) -> None:
        _identifier(self.first, "first")
        _identifier(self.second, "second")
        _integer(self.step_qdb, "step_qdb")

    def to_dict(self) -> dict[str, Any]:
        return {"first": self.first, "second": self.second, "step_qdb": self.step_qdb}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CosrPair":
        return cls(**_known_fields(cls, data))


@dataclass(frozen=True)
class CosrLimits:
    """What the clients of a Co-SR pair must still receive. Assumptions, not standards.

    * ``cell_edge_qdbm``: power of the wanted signal at the worst client of a radio
      that does not say so itself (``Radio.client_victim_qdbm``), here -67 dBm;
    * ``min_sinr_qdb``: signal over interference plus noise, here 10 dB;
    * ``noise_qdbm``: receiver noise in 20 MHz, here -94 dBm (7 dB noise figure).
    """

    cell_edge_qdbm: int = -268
    min_sinr_qdb: int = 40
    noise_qdbm: int = -376


@dataclass(frozen=True)
class RrmWeights(_Record):
    """Weights of the RRM cost, in milli 20 MHz-equivalent airtime.

    The defaults are placeholders, not calibrated values.

    * ``beta_milli``: reward per doubling of channel width, by band;
    * ``lambda_v_milli``: cost of moving one radio off its live option;
    * ``max_radio_loss_milli``: optional limit on what any one radio may lose.
    """

    beta_milli: Mapping[Band, int] = field(
        default_factory=lambda: {"2g4": 0, "5g": 500, "6g": 1000}
    )
    lambda_v_milli: int = 100
    max_radio_loss_milli: int | None = None

    def __post_init__(self) -> None:
        beta = _mapping(self.beta_milli, "beta_milli")
        if set(beta) != set(BANDS):
            raise ValueError(f"beta_milli needs exactly the bands {', '.join(BANDS)}")
        _optional_integer(self.max_radio_loss_milli, "max_radio_loss_milli")
        _integer(self.lambda_v_milli, "lambda_v_milli")
        for value in (*beta.values(), self.lambda_v_milli, self.max_radio_loss_milli or 0):
            _integer(value, "weight")
            if value < 0:
                raise ValueError("weights must not be negative")
        _set(self, "beta_milli", MappingProxyType(beta))

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta_milli": dict(sorted(self.beta_milli.items())),
            "lambda_v_milli": self.lambda_v_milli,
            "max_radio_loss_milli": self.max_radio_loss_milli,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RrmWeights":
        return cls(**_known_fields(cls, data))


def utc(value: Any, name: str) -> datetime:
    """Return ``value`` if it is a UTC time; naive and other-zone times are errors."""
    _instance(value, datetime, name)
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
    result: datetime = value.replace(tzinfo=timezone.utc)
    return result


# Invalid values raise ValueError whatever is wrong with them, so that callers
# reading a site file have a single error to handle.


def _set(record: object, name: str, value: object) -> None:
    object.__setattr__(record, name, value)


def _one_of(value: Any, allowed: tuple[Any, ...], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(map(str, allowed))}")


def _instance(value: Any, kind: type, name: str) -> None:
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be of type {kind.__name__}")  # noqa: TRY004


def _integer(value: Any, name: str) -> None:
    if type(value) is not int:  # bool is not accepted either
        raise ValueError(f"{name} must be an integer")


def _optional_integer(value: Any, name: str) -> None:
    if value is not None:
        _integer(value, name)


def _boolean(value: Any, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _meters(value: Any) -> float:
    """One coordinate as a float, so that 5, 5.0 and -0.0 have a single spelling."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("AP coordinates must be finite numbers")
    return float(value) + 0.0


def _identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _integer_set(value: Any, name: str) -> None:
    _instance(value, frozenset, name)
    for item in value:
        _integer(item, f"{name} entry")


def _tuple_of(value: Any, kind: type, name: str) -> None:
    _instance(value, tuple, name)
    for item in value:
        _instance(item, kind, f"{name} entry")


def _mapping(value: Any, name: str) -> dict[Any, Any]:
    """Return a copy, so later changes to the caller's mapping have no effect."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")  # noqa: TRY004
    return dict(value)


def _list(value: Any, name: str) -> list[Any]:
    _instance(value, list, name)
    return list(value)


def _known_fields(cls: Any, data: Any) -> dict[str, Any]:
    values = _mapping(data, cls.__name__)
    known = {item.name: item for item in fields(cls)}
    unknown = sorted(str(key) for key in values if key not in known)
    missing = sorted(
        name
        for name, item in known.items()
        if name not in values and item.default is MISSING and item.default_factory is MISSING
    )
    for problem, names in (("unknown", unknown), ("missing", missing)):
        if names:
            raise ValueError(f"{problem} field(s) in {cls.__name__}: {', '.join(names)}")
    return values


def _convert(values: dict[str, Any], name: str, convert: Any) -> None:
    if name in values:
        values[name] = convert(values[name], name)


def _set_from_json(value: Any, name: str) -> frozenset[int]:
    items = _list(value, name)
    for item in items:
        _integer(item, f"{name} entry")
    return frozenset(items)


def _subchannel_from_json(key: Any, name: str) -> int:
    """JSON object keys are always strings."""
    if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
        raise ValueError(f"{name} keys must be subchannel numbers")
    return int(key)


def _datetime_from_json(value: Any, name: str) -> datetime:
    _instance(value, str, name)
    try:
        # Python 3.10 does not read the "Z" suffix.
        return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        raise ValueError(f"{name} must be an ISO 8601 time") from None
