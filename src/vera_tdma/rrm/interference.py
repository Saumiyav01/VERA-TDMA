"""How much airtime each radio can cost another, in integers.

``a(u -> v)`` is the share of radio ``v``'s airtime lost while radio ``u``
transmits on spectrum ``v`` uses, in thousandths ("milli"). Powers are whole
quarter-dBm before any threshold is applied, so every decision is exact.

The path-loss model itself needs logarithms. They are taken with ``Decimal``,
whose ``log10`` is correctly rounded, so results are the same on every platform.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Context, Decimal, localcontext
from functools import cache, lru_cache
from itertools import combinations, pairwise
from types import MappingProxyType
from typing import Any, Literal, get_args

from ..core.node import Node
from ..core.spatial import candidate_pairs
from .channels import load_table
from .model import BANDS, Band, Radio, SitePlan, WidthMhz

# Signal-detect threshold on v's primary 20 MHz, by the width of u's transmission:
# -82 dBm at 20 MHz, 3 dB higher per doubling.
PRIMARY_THRESHOLD_QDBM: Mapping[WidthMhz, int] = MappingProxyType(
    {20: -328, 40: -316, 80: -304, 160: -292, 320: -280}
)
# Signal-detect threshold on v's secondary channels: -72 dBm.
SECONDARY_THRESHOLD_QDBM = -288
# Energy detect, -62 dBm. It is what applies to signals that are not Wi-Fi; all
# radios modelled here are Wi-Fi, for which the lower signal-detect level decides.
ENERGY_DETECT_QDBM = -248

# A pair is dropped when its four largest weights together stay below this.
PRUNE_BELOW_MILLI = 40

_DECIMAL = Context(prec=28)
_WIDTHS: tuple[WidthMhz, ...] = get_args(WidthMhz)


@dataclass(frozen=True)
class Ramps:
    """Loss below each kind of threshold, from ``data/interference_ramp_us.yaml``.

    Entry ``i`` is the loss in milli at ``i`` quarter-dB below the threshold; past
    the end there is none.
    """

    primary: tuple[int, ...]
    secondary: tuple[int, ...]


@dataclass(frozen=True)
class PathLossModel:
    """Log-distance path loss: ``reference + 10 n log10(d / 1 m) + floors``."""

    # Free-space loss at 1 m for 2.45, 5.5 and 6.5 GHz, in quarter-dB.
    reference_loss_qdb: Mapping[Band, int] = field(
        default_factory=lambda: MappingProxyType({"2g4": 161, "5g": 189, "6g": 195})
    )
    exponent_milli: int = 3000
    floor_loss_qdb: int = 64
    floor_height_m: int = 4


DEFAULT_PATH_LOSS = PathLossModel()


@dataclass(frozen=True)
class DirectedWeight:
    """Effect of one radio on another.

    ``rssi_qdbm`` is the larger of the power at the victim AP and at its
    cell-edge clients. It is ``None`` when the victim does not hear the source.
    """

    rssi_qdbm: int | None
    source: Literal["measured", "path_loss", "not_heard"]
    primary_milli: Mapping[WidthMhz, int]
    secondary_milli: int


@dataclass(frozen=True)
class InterferenceGraph:
    """Directed weights between co-band radios, after pruning.

    Both directions of a kept pair are present, in natural ID order.
    """

    weights: Mapping[tuple[str, str], DirectedWeight]
    model: PathLossModel

    def primary_milli(self, source: str, victim: str, source_width_mhz: WidthMhz) -> int:
        """Loss per unit of airtime when ``source`` covers the victim's primary."""
        weight = self.weights.get((source, victim))
        return 0 if weight is None else weight.primary_milli[source_width_mhz]

    def secondary_milli(self, source: str, victim: str) -> int:
        """Loss per unit of airtime when ``source`` covers a secondary channel."""
        weight = self.weights.get((source, victim))
        return 0 if weight is None else weight.secondary_milli

    def metadata(self) -> dict[str, Any]:
        """Every parameter behind the weights, for the run manifest."""
        ramps = load_table("interference_ramp", "us")
        return {
            "primary_threshold_qdbm": {str(w): t for w, t in PRIMARY_THRESHOLD_QDBM.items()},
            "secondary_threshold_qdbm": SECONDARY_THRESHOLD_QDBM,
            "primary_ramp": {str(below): milli for below, milli in ramps["primary"].items()},
            "secondary_ramp": {str(below): milli for below, milli in ramps["secondary"].items()},
            "ramp_calibrated": ramps["calibrated"],
            "ramp_basis": ramps["basis"],
            "prune_below_milli": PRUNE_BELOW_MILLI,
            "reference_loss_qdb": dict(self.model.reference_loss_qdb),
            "exponent_milli": self.model.exponent_milli,
            "floor_loss_qdb": self.model.floor_loss_qdb,
            "floor_height_m": self.model.floor_height_m,
        }


@cache
def load_ramps() -> Ramps:
    """The ramps for IEEE 802.11 receivers, which are the same in every region."""
    data = load_table("interference_ramp", "us")
    return Ramps(parse_ramp(data["primary"]), parse_ramp(data["secondary"]))


def parse_ramp(points: Mapping[int, int]) -> tuple[int, ...]:
    """Expand ``{quarter-dB below the threshold: milli}`` to one entry per step.

    A ramp starts at full loss, ends at none and never rises, so a weaker signal
    can never cost more than a stronger one.
    """
    offsets = list(points)
    values = list(points.values())
    if not all(type(number) is int for number in (*offsets, *values)):
        raise ValueError("a ramp must map integers to integers")
    if len(points) < 2 or offsets[0] != 0 or values[0] != 1000 or values[-1] != 0:
        raise ValueError("a ramp must run from 1000 at 0 down to 0")
    if any(b <= a for a, b in pairwise(offsets)) or any(b > a for a, b in pairwise(values)):
        raise ValueError("a ramp must list increasing offsets and never rise")
    ramp = [1000]
    for (a, high), (b, low) in pairwise(points.items()):
        ramp += [
            _divide(high * (b - i) + low * (i - a), b - a) for i in range(a + 1, b + 1)
        ]
    return tuple(ramp)


def airtime_loss_milli(
    rssi_qdbm: int, threshold_qdbm: int, duty_cycle_milli: int, ramp: tuple[int, ...]
) -> int:
    """Full loss at the threshold and above, less below it as the ramp says."""
    below = max(threshold_qdbm - rssi_qdbm, 0)
    return _divide(ramp[below] * duty_cycle_milli, 1000) if below < len(ramp) else 0


def path_loss_qdb(
    model: PathLossModel,
    band: Band,
    first: tuple[float, float, int],
    second: tuple[float, float, int],
) -> int:
    """Loss between two ``(x_m, y_m, floor)`` positions, to the nearest quarter-dB."""
    floors = abs(first[2] - second[2])
    with localcontext(_DECIMAL):
        dx = Decimal(repr(first[0])) - Decimal(repr(second[0]))
        dy = Decimal(repr(first[1])) - Decimal(repr(second[1]))
        dz = floors * model.floor_height_m
        squared = max(dx * dx + dy * dy + dz * dz, Decimal(1))  # never closer than 1 m
        # 4 quarters * 10 n log10(d) = 20 n log10(d^2)
        distance_loss = squared.log10() * model.exponent_milli / 50
        return (
            model.reference_loss_qdb[band]
            + _round(distance_loss)
            + floors * model.floor_loss_qdb
        )


def build_interference(
    site: SitePlan,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    *,
    check_all_pairs: bool = False,
) -> InterferenceGraph:
    """Compute the weights between all radios that share a band.

    A measured RSSI always wins. Otherwise the power follows from the AP
    coordinates. Where there is neither, the radio counts as not heard, which is
    what its absence from a neighbor report means. A radio with no coordinates
    and no measurements at all is an error, because it would look free of
    interference. Measurements for unknown radios or between bands are ignored.

    ``check_all_pairs`` evaluates even pairs that the distance filter would skip.
    The result is the same; the verifier uses it so as not to trust the filter.
    """
    weights: dict[tuple[str, str], DirectedWeight] = {}
    for band in BANDS:
        radios = [radio for radio in site.radios if radio.band == band]
        for i, j in _pairs_to_check(site, radios, model, check_all_pairs):
            u, v = radios[i], radios[j]
            there, back = _weight(site, model, u, v), _weight(site, model, v, u)
            total = sum(
                w.primary_milli[20] + w.secondary_milli  # 20 MHz has the lowest threshold
                for w in (there, back)
            )
            if total >= PRUNE_BELOW_MILLI:
                weights[u.radio_id, v.radio_id] = there
                weights[v.radio_id, u.radio_id] = back
    return InterferenceGraph(MappingProxyType(weights), model)


def _weight(site: SitePlan, model: PathLossModel, u: Radio, v: Radio) -> DirectedWeight:
    places = site.ap_coordinates_m
    from_place, to_place = places.get(u.ap_id), places.get(v.ap_id)
    measured = site.measured_rssi_qdbm.get((u.radio_id, v.radio_id))
    rssi: int | None = None
    source: Literal["measured", "path_loss", "not_heard"] = "not_heard"
    if measured is not None:
        rssi, source = measured, "measured"
    elif from_place is not None and to_place is not None:
        rssi = u.eirp_qdbm - path_loss_qdb(model, u.band, from_place, to_place)
        source = "path_loss"
    if rssi is not None and v.client_victim_qdbm is not None:
        floors = abs(from_place[2] - to_place[2]) if from_place and to_place else 0
        at_client = rssi + _client_gain_qdb(
            model,
            v.band,
            distance_loss=u.eirp_qdbm - rssi - floors * model.floor_loss_qdb,
            cell_loss=v.eirp_qdbm - v.client_victim_qdbm,
        )
        rssi = max(rssi, at_client)
    if rssi is None:
        return DirectedWeight(None, source, MappingProxyType(dict.fromkeys(_WIDTHS, 0)), 0)
    ramps = load_ramps()
    return DirectedWeight(
        rssi_qdbm=rssi,
        source=source,
        primary_milli=MappingProxyType(
            {
                width: airtime_loss_milli(rssi, threshold, u.duty_cycle_milli, ramps.primary)
                for width, threshold in PRIMARY_THRESHOLD_QDBM.items()
            }
        ),
        secondary_milli=airtime_loss_milli(
            rssi, SECONDARY_THRESHOLD_QDBM, u.duty_cycle_milli, ramps.secondary
        ),
    )


def _client_gain_qdb(
    model: PathLossModel, band: Band, *, distance_loss: int, cell_loss: int
) -> int:
    """How much louder ``u`` is at ``v``'s cell-edge clients than at ``v`` itself.

    ``client_victim_qdbm`` is the power at which those clients hear their own AP,
    which fixes the cell radius. The worst client sits on the side facing ``u``.
    Distances follow from the losses, so this also works for measured RSSI.
    """
    with localcontext(_DECIMAL):
        to_ap = _distance_m(model, band, distance_loss)
        to_client = max(to_ap - _distance_m(model, band, cell_loss), Decimal(1))
        return _round((to_ap / to_client).log10() * model.exponent_milli / 25)


def _distance_m(model: PathLossModel, band: Band, loss_qdb: int) -> Decimal:
    """Distance at which the same-floor loss is ``loss_qdb``; at least 1 m."""
    return _power_of_ten(
        25 * max(loss_qdb - model.reference_loss_qdb[band], 0), model.exponent_milli
    )


@lru_cache(maxsize=4096)
def _power_of_ten(numerator: int, denominator: int) -> Decimal:
    """``10 ** (numerator / denominator)``. Slow in Decimal, and often repeated."""
    with localcontext(_DECIMAL):
        return Decimal(10) ** (Decimal(numerator) / denominator)


def _pairs_to_check(
    site: SitePlan, radios: list[Radio], model: PathLossModel, check_all_pairs: bool
) -> list[tuple[int, int]]:
    """Index pairs ``i < j`` that may interfere; all others certainly do not."""
    if len(radios) < 2:
        return []
    index = {radio.radio_id: i for i, radio in enumerate(radios)}
    pairs = {
        (min(index[u], index[v]), max(index[u], index[v]))
        for u, v in site.measured_rssi_qdbm
        if u in index and v in index
    }
    measured = {i for pair in pairs for i in pair}
    placed = [i for i, radio in enumerate(radios) if radio.ap_id in site.ap_coordinates_m]
    for i in sorted(set(range(len(radios))) - measured - set(placed)):
        raise ValueError(
            f"radio {radios[i].radio_id!r} has neither AP coordinates nor measured RSSI"
        )
    if check_all_pairs:
        return list(combinations(range(len(radios)), 2))
    nodes = []
    for i in placed:
        x, y, _ = site.ap_coordinates_m[radios[i].ap_id]
        nodes.append(Node(radios[i].radio_id, x, y))
    if nodes:
        reach = _reach_m(model, radios)
        pairs.update((placed[a], placed[b]) for a, b in candidate_pairs(nodes, reach))
    return sorted(pairs)


def _reach_m(model: PathLossModel, radios: list[Radio]) -> float:
    """Distance beyond which path loss leaves every weight at zero.

    The strongest radio must fall to the bottom of the lower ramp at the client
    nearest to it. Floors only add loss. Rounding to quarter-dB moves each loss
    by at most half a step, which the two extra steps more than cover.
    """
    band = radios[0].band
    strongest = max(radio.eirp_qdbm for radio in radios)
    silent = strongest - min(
        PRIMARY_THRESHOLD_QDBM[20] - len(load_ramps().primary),
        SECONDARY_THRESHOLD_QDBM - len(load_ramps().secondary),
    )
    with localcontext(_DECIMAL):
        cell = max(
            (
                _distance_m(model, band, radio.eirp_qdbm - radio.client_victim_qdbm)
                for radio in radios
                if radio.client_victim_qdbm is not None
            ),
            default=Decimal(0),
        )
        one_step = _power_of_ten(25, model.exponent_milli)
        return float((_distance_m(model, band, silent + 2) + cell) * one_step)


def _round(value: Decimal) -> int:
    """Nearest integer, halves up."""
    return int((value + Decimal("0.5")).to_integral_value(ROUND_FLOOR))


def _divide(numerator: int, denominator: int) -> int:
    """Nearest integer to the quotient, halves up."""
    return (2 * numerator + denominator) // (2 * denominator)
