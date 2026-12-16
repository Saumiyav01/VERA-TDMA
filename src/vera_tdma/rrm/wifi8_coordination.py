"""Wi-Fi 8 (802.11bn) coordination proposals for radios stuck on one channel.

Where channels are scarce, a plan leaves radios that hear each other on the same
primary. Two primitives can soften that, and this module proposes where:

* **Co-SR**: both radios of a pair cut their power, so that neither defers to the
  other and they transmit at the same time.
* **Co-TDMA**: radios take turns in fixed shares of the airtime. Radios that do not
  hear each other share a turn.

Both need a shared primary 20 MHz channel. These are static proposals on top of a
published plan, which they never change; granting each TXOP is up to the firmware.
In the 802.11bn drafts an agreement joins two APs, so a larger group stands for
several agreements.

``verify.rrm_verifier.verify_coordination`` checks the proposals independently.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Context, Decimal, localcontext
from typing import Any

import networkx as nx

from ..ordering import natural_sort_key
from ..scheduling.dsatur import dsatur_color
from .interference import (
    DEFAULT_PATH_LOSS,
    PRIMARY_THRESHOLD_QDBM,
    PathLossModel,
    airtime_loss_milli,
    build_interference,
    load_ramps,
)
from .model import (
    COSR_STEPS_QDB,
    ChannelOption,
    CosrLimits,
    CosrPair,
    Radio,
    SitePlan,
    TxopGroup,
    TxopSlot,
)

Assignment = Mapping[str, ChannelOption]
Powers = Mapping[tuple[str, str], int]


@dataclass(frozen=True)
class CoordinationPlan:
    """Proposals and what they change, in milli 20 MHz-equivalent airtime.

    ``primary_loss``: airtime lost to radios heard on the same primary, as the
    planner's cost counts it. Without coordination that is the sum over all of them
    and can exceed the time there is; with turns a radio loses at most the turns of
    others. Part of the reduction is therefore a fairer count, not more airtime.

    ``carried``: the load that fits, per 20 MHz. ``contending`` assumes an ideal
    channel that radios share in proportion to their load, without collisions or
    backoff. The difference to ``coordinated`` is a gain in airtime.
    """

    cosr_pairs: tuple[CosrPair, ...]
    txop_groups: tuple[TxopGroup, ...]
    primary_loss_before_milli: int
    primary_loss_after_cosr_milli: int
    primary_loss_after_milli: int
    offered_milli: int
    carried_contending_milli: int
    carried_coordinated_milli: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cosr_pairs": [pair.to_dict() for pair in self.cosr_pairs],
            "txop_groups": [group.to_dict() for group in self.txop_groups],
            "primary_loss_before_milli": self.primary_loss_before_milli,
            "primary_loss_after_cosr_milli": self.primary_loss_after_cosr_milli,
            "primary_loss_after_milli": self.primary_loss_after_milli,
            "offered_milli": self.offered_milli,
            "carried_contending_milli": self.carried_contending_milli,
            "carried_coordinated_milli": self.carried_coordinated_milli,
        }


def plan_coordination(
    site: SitePlan,
    assignment: Assignment,
    *,
    limits: CosrLimits | None = None,
    model: PathLossModel = DEFAULT_PATH_LOSS,
) -> CoordinationPlan:
    """Propose Co-SR pairs first, then Co-TDMA for the conflicts that remain."""
    pairs = plan_cosr_pairs(site, assignment, limits=limits, model=model)
    groups = plan_cotdma_txops(site, assignment, pairs=pairs, model=model)
    powers = _powers(site, model)
    conflicts = _conflicts(site, assignment, powers)
    remaining = _conflicts(site, assignment, powers, pairs)
    radios = {radio.radio_id: radio for radio in site.radios}
    turn = _airtime(groups)

    def lost(name: str, graph: "nx.Graph[str]") -> int:
        return sum(radios[other].duty_cycle_milli for other in graph[name])

    def size(name: str) -> int:
        option = assignment[name]
        return len(option.subchannels) - len(option.punctured)

    # What still leaks between the two radios of a pair.
    leak = sum(
        _pair_loss(powers, assignment, radios[a], radios[b], pair.step_qdb)
        for pair in pairs
        for a, b in ((pair.first, pair.second), (pair.second, pair.first))
    )
    after_cosr = {name: lost(name, remaining) for name in radios}
    after = {
        name: min(loss, 1000 - turn[name]) if name in turn else loss
        for name, loss in after_cosr.items()
    }
    return CoordinationPlan(
        cosr_pairs=pairs,
        txop_groups=groups,
        primary_loss_before_milli=sum(size(v) * lost(v, conflicts) for v in radios),
        primary_loss_after_cosr_milli=leak + sum(size(v) * after_cosr[v] for v in radios),
        primary_loss_after_milli=leak + sum(size(v) * after[v] for v in radios),
        offered_milli=sum(radio.duty_cycle_milli for radio in site.radios),
        carried_contending_milli=sum(_contending(radios, v, conflicts) for v in radios),
        carried_coordinated_milli=sum(
            min(radios[v].duty_cycle_milli, turn[v])
            if v in turn
            else _contending(radios, v, remaining)
            for v in radios
        ),
    )


def plan_cosr_pairs(
    site: SitePlan,
    assignment: Assignment,
    *,
    limits: CosrLimits | None = None,
    model: PathLossModel = DEFAULT_PATH_LOSS,
) -> tuple[CosrPair, ...]:
    """Pairs that could transmit at once if both cut power by 3, 6 or 9 dB.

    A pair qualifies if at least one radio defers now, neither would after the cut,
    and the worst clients of both still get ``limits.min_sinr_qdb``. Interference
    from third radios is not counted. Of the steps that qualify, the one that frees
    the most airtime wins, then the smallest. Each radio joins at most one pair, and
    the pairs that free the most airtime are chosen first.
    """
    limits = limits or CosrLimits()
    powers = _powers(site, model)
    radios = {radio.radio_id: radio for radio in site.radios}
    edges = {
        name: limits.cell_edge_qdbm
        if radio.client_victim_qdbm is None
        else radio.client_victim_qdbm
        for name, radio in radios.items()
    }
    at_clients = _powers(
        replace(
            site,
            radios=tuple(replace(r, client_victim_qdbm=edges[r.radio_id]) for r in site.radios),
        ),
        model,
    )
    found: list[tuple[int, int, Any, Any, CosrPair]] = []
    for a, b in _conflicts(site, assignment, powers).edges:
        a, b = sorted((a, b), key=natural_sort_key)
        both = ((a, b), (b, a))
        now = sum(_pair_loss(powers, assignment, radios[u], radios[v], 0) for u, v in both)
        for step in COSR_STEPS_QDB:
            if any(
                _detects(powers, assignment, u, v, step)
                or not _clear_enough(
                    signal=edges[v] - step,
                    interference=at_clients[u, v] - step,
                    noise=limits.noise_qdbm,
                    subchannels=assignment[v].width_mhz // 20,
                    required=limits.min_sinr_qdb,
                )
                for u, v in both
            ):
                continue
            then = sum(_pair_loss(powers, assignment, radios[u], radios[v], step) for u, v in both)
            if then < now:
                key = natural_sort_key(a), natural_sort_key(b)
                found.append((then - now, step, *key, CosrPair(a, b, step)))
    taken: set[str] = set()
    chosen = []
    for *_, pair in sorted(found, key=lambda item: item[:4]):
        if pair.first not in taken and pair.second not in taken:
            taken |= {pair.first, pair.second}
            chosen.append(pair)
    return tuple(chosen)


def plan_cotdma_txops(
    site: SitePlan,
    assignment: Assignment,
    *,
    pairs: Sequence[CosrPair] = (),
    model: PathLossModel = DEFAULT_PATH_LOSS,
) -> tuple[TxopGroup, ...]:
    """Divide the airtime among radios that hear each other on one primary.

    Each connected set of such radios is a group. DSATUR gives its radios turns so
    that no two that hear each other share one; each turn gets a share of the time in
    proportion to its largest load, and the shares add up to exactly 1000. A radio
    also joins any other turn in which it hears nobody. ``pairs`` may share turns.

    A group in which fixed turns would carry less than an ideal shared channel is
    left out.
    """
    graph = _conflicts(site, assignment, _powers(site, model), pairs)
    radios = {radio.radio_id: radio for radio in site.radios}
    groups = []
    for component in nx.connected_components(graph):
        if len(component) < 2:
            continue
        members = sorted(component, key=natural_sort_key)
        colors, count = dsatur_color(graph.subgraph(members))
        turns = [[v for v in members if colors[v] == color] for color in range(count)]
        shares = _divide_time([max(radios[v].duty_cycle_milli for v in turn) for turn in turns])
        for turn in turns:
            for v in members:
                if v not in turn and not any(graph.has_edge(v, u) for u in turn):
                    turn.append(v)
        option = assignment[members[0]]
        group = TxopGroup(
            option.band,
            option.primary,
            tuple(
                TxopSlot(share, tuple(sorted(turn, key=natural_sort_key)))
                for share, turn in zip(shares, turns, strict=True)
            ),
        )
        airtime = _airtime([group])
        carried = sum(min(radios[v].duty_cycle_milli, airtime[v]) for v in members)
        if carried >= sum(_contending(radios, v, graph) for v in members):
            groups.append(group)
    return tuple(sorted(groups, key=lambda g: (g.band, g.primary, g.slots[0].radio_ids)))


def _powers(site: SitePlan, model: PathLossModel) -> Powers:
    """What each radio receives from each other, for pairs that matter at full load."""
    busy = tuple(replace(radio, duty_cycle_milli=1000) for radio in site.radios)
    weights = build_interference(replace(site, radios=busy), model).weights
    return {
        pair: weight.rssi_qdbm for pair, weight in weights.items() if weight.rssi_qdbm is not None
    }


def _detects(
    powers: Powers, assignment: Assignment, source: str, victim: str, step: int = 0
) -> bool:
    power = powers.get((source, victim))
    threshold = PRIMARY_THRESHOLD_QDBM[assignment[source].width_mhz]
    return power is not None and power - step >= threshold


def _conflicts(
    site: SitePlan, assignment: Assignment, powers: Powers, pairs: Sequence[CosrPair] = ()
) -> "nx.Graph[str]":
    """Radios on one primary of which at least one defers to the other."""
    graph: nx.Graph[str] = nx.Graph()
    graph.add_nodes_from(radio.radio_id for radio in site.radios)
    for u, v in powers:
        mine, theirs = assignment[u], assignment[v]
        if mine.primary == theirs.primary and _detects(powers, assignment, u, v):
            graph.add_edge(u, v)
    graph.remove_edges_from([(pair.first, pair.second) for pair in pairs])
    return graph


def _pair_loss(
    powers: Powers, assignment: Assignment, source: Radio, victim: Radio, step: int
) -> int:
    """Airtime ``victim`` loses to ``source`` on its primary when both cut ``step``."""
    power = powers.get((source.radio_id, victim.radio_id))
    if power is None:
        return 0
    option = assignment[victim.radio_id]
    threshold = PRIMARY_THRESHOLD_QDBM[assignment[source.radio_id].width_mhz]
    return len(option.subchannels - option.punctured) * airtime_loss_milli(
        power - step, threshold, source.duty_cycle_milli, load_ramps().primary
    )


def _clear_enough(
    *, signal: int, interference: int, noise: int, subchannels: int, required: int
) -> bool:
    """Whether signal over interference plus noise reaches ``required``.

    All of the interference is taken to fall into the victim's channel.
    """
    with localcontext(Context(prec=40)):

        def linear(quarter_db: int) -> Decimal:
            return Decimal(10) ** (Decimal(quarter_db) / 40)

        return linear(signal - required) >= linear(interference) + subchannels * linear(noise)


def _divide_time(loads: list[int]) -> list[int]:
    """Split 1000 in proportion to ``loads`` by largest remainder, at least 1 each."""
    loads = [max(load, 1) for load in loads]
    total = sum(loads)
    shares = [1000 * load // total for load in loads]
    by_remainder = sorted(range(len(loads)), key=lambda i: (-(1000 * loads[i] % total), i))
    for i in by_remainder[: 1000 - sum(shares)]:
        shares[i] += 1
    while min(shares) < 1:
        shares[shares.index(max(shares))] -= 1
        shares[shares.index(min(shares))] += 1
    return shares


def _airtime(groups: Sequence[TxopGroup]) -> dict[str, int]:
    """Total share of the time in which each grouped radio may transmit."""
    total: dict[str, int] = {}
    for group in groups:
        for slot in group.slots:
            for name in slot.radio_ids:
                total[name] = total.get(name, 0) + slot.share_milli
    return total


def _contending(radios: Mapping[str, Radio], name: str, graph: "nx.Graph[str]") -> int:
    """Load a radio gets through if it shares an ideal channel with all it hears."""
    mine = radios[name].duty_cycle_milli
    total = mine + sum(radios[other].duty_cycle_milli for other in graph[name])
    return mine if total <= 1000 else 1000 * mine // total
