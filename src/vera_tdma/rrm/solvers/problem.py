"""One site as plain integers, shared by the RRM solvers.

Radios and their legal options are numbered, channel sets are bit masks, and the
cost of every option of a radio against one neighbor comes as a single vector.
Costs are those of ``rrm.objective``; a test holds the two equal.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import combinations
from typing import get_args

from ..channels import (
    IsolationTable,
    allowed_options,
    load_channel_table,
    load_isolation_table,
)
from ..interference import DEFAULT_PATH_LOSS, DirectedWeight, PathLossModel
from ..model import Band, ChannelOption, Radio, RrmWeights, SitePlan, WidthMhz
from ..objective import RrmObjectiveModel

_WIDTHS: tuple[WidthMhz, ...] = get_args(WidthMhz)
_CACHED_VALUES = 2_000_000  # cost values kept in memory, over all vectors


class RrmSolverError(ValueError):
    """No plan that satisfies every rule was found."""


@dataclass(frozen=True, eq=False)  # compared by identity: equal domains are shared
class Domain:
    """The legal options of a radio, and what the cost needs to know of each."""

    options: tuple[ChannelOption, ...]
    can_puncture: bool
    active: tuple[int, ...]  # bit mask of the transmitted subchannels
    primary: tuple[int, ...]  # bit mask of the primary
    size: tuple[int, ...]  # number of transmitted subchannels
    width: tuple[int, ...]  # index into the widths 20, 40, 80, 160, 320

    def lost_secondary(self, option: int, interferer: int) -> int:
        """Secondary subchannels lost to a transmission on the mask ``interferer``."""
        hits = (self.active[option] & interferer & ~self.primary[option]).bit_count()
        return hits if self.can_puncture or not hits else self.size[option] - 1


class RrmProblem:
    """Everything a solver needs to price and check a plan.

    A plan is a list with one option index per radio, in the order of ``ids``.
    Without ``isolation`` the packaged table of the site's SKU applies.
    """

    def __init__(
        self,
        site: SitePlan,
        now: datetime,
        weights: RrmWeights,
        model: PathLossModel = DEFAULT_PATH_LOSS,
        isolation: IsolationTable | None = None,
    ) -> None:
        self.site = site
        self.isolation = isolation or load_isolation_table(site.sku)
        self.objective = RrmObjectiveModel.build(site, weights, model)
        self.limit = weights.max_radio_loss_milli
        self.ids = tuple(radio.radio_id for radio in site.radios)
        index = {radio_id: v for v, radio_id in enumerate(self.ids)}
        self.domains = _domains(site, now)
        self.alone = [
            [self.objective.option_milli(radio_id, option) for option in domain.options]
            for radio_id, domain in zip(self.ids, self.domains, strict=True)
        ]
        # Directed weights by (source, victim). Both directions are always present.
        self.weights: dict[tuple[int, int], DirectedWeight] = {
            (index[u], index[v]): weight
            for (u, v), weight in self.objective.interference.weights.items()
        }
        self.neighbors: list[list[int]] = [[] for _ in self.ids]
        for u, v in sorted(self.weights):
            self.neighbors[v].append(u)
        # Radios in the same chassis, whose options may exclude each other.
        self.partners: list[list[int]] = [[] for _ in self.ids]
        for (i, first), (j, second) in combinations(enumerate(site.radios), 2):
            if first.ap_id == second.ap_id:
                self.partners[i].append(j)
                self.partners[j].append(i)
        largest = max((len(domain.options) for domain in self.domains), default=1)
        self.vector = lru_cache(maxsize=_CACHED_VALUES // largest + 1)(self._vector)
        self._table = load_channel_table(site.region)
        self.forbidden = lru_cache(maxsize=None)(self._forbidden)
        self._ruled_out = lru_cache(maxsize=None)(self._find_ruled_out)
        self._blocks = lru_cache(maxsize=None)(self._list_blocks)
        self._overlaps = lru_cache(maxsize=None)(self._count_overlaps)
        self.overlap_price = lru_cache(maxsize=None)(self._overlap_price)
        self._overlap_shapes = lru_cache(maxsize=None)(self._list_overlap_shapes)

    def _vector(self, v: int, u: int, choice: int) -> list[int]:
        """Cost between ``v`` and ``u``, both directions, for every option of ``v``.

        ``choice`` is the option of ``u``.
        """
        into, out = self.weights[u, v], self.weights[v, u]
        mine, theirs = self.domains[v], self.domains[u]
        primary_in = into.primary_milli[_WIDTHS[theirs.width[choice]]]
        secondary_in, secondary_out = into.secondary_milli, out.secondary_milli
        primary_out = [out.primary_milli[width] for width in _WIDTHS]
        return [
            primary_in * p_in
            + secondary_in * s_in
            + primary_out[width] * p_out
            + secondary_out * s_out
            for p_in, s_in, p_out, s_out, width in zip(
                *self._overlaps(mine, theirs, choice), mine.width, strict=True
            )
        ]

    def _count_overlaps(
        self, mine: Domain, theirs: Domain, choice: int
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Subchannels lost per option of ``mine``: at my primary, at my secondaries,
        and the same two for the radio that uses ``choice`` of ``theirs``.
        """
        active, primary = theirs.active[choice], theirs.primary[choice]
        size = theirs.size[choice]
        return (
            [n if p & active else 0 for n, p in zip(mine.size, mine.primary, strict=True)],
            [mine.lost_secondary(option, active) for option in range(len(mine.options))],
            [size if primary & mask else 0 for mask in mine.active],
            [theirs.lost_secondary(choice, mask) for mask in mine.active],
        )

    def _overlap_price(self, v: int, u: int) -> int:
        """The least the pair can cost per subchannel on which both transmit."""
        into, out = self.weights[u, v], self.weights[v, u]
        pri_in = [into.primary_milli[width] for width in _WIDTHS]
        pri_out = [out.primary_milli[width] for width in _WIDTHS]
        sec_in, sec_out = into.secondary_milli, out.secondary_milli
        return min(
            (
                (pri_in[wu] * p_in + sec_in * s_in + pri_out[wv] * p_out + sec_out * s_out) // n
                for p_in, s_in, p_out, s_out, wv, wu, n in self._overlap_shapes(
                    self.domains[v], self.domains[u]
                )
            ),
            default=0,
        )

    def _list_overlap_shapes(
        self, mine: Domain, theirs: Domain
    ) -> frozenset[tuple[int, int, int, int, int, int, int]]:
        """Every distinct way in which options of two domains overlap."""
        return frozenset(
            (p_in, s_in, p_out, s_out, mine_width, theirs.width[choice], shared)
            for choice, active in enumerate(theirs.active)
            for p_in, s_in, p_out, s_out, mine_width, mask in zip(
                *self._overlaps(mine, theirs, choice), mine.width, mine.active, strict=True
            )
            if (shared := (mask & active).bit_count())
        )

    def _forbidden(self, v: int, u: int, choice: int) -> frozenset[int]:
        """Options of ``v`` that its chassis partner ``u`` rules out with ``choice``."""
        first, second = self.site.radios[v], self.site.radios[u]
        if self.isolation.rule(first.band, second.band) is None:
            return frozenset(range(len(self.domains[v].options)))
        theirs = self.domains[u].options[choice]
        return self._ruled_out(
            self.domains[v],
            first.eirp_qdbm,
            second.band,
            self._table.edges_mhz(theirs),
            self._table.max_eirp_qdbm(theirs) - second.eirp_qdbm,
        )

    def _find_ruled_out(
        self, mine: Domain, eirp: int, band: Band, edges: tuple[int, int], margin: int
    ) -> frozenset[int]:
        """Options of ``mine`` too close to a partner's block at ``edges``.

        Where both must cut power, ``margin`` is how far the partner already is
        below its own limit. Many chassis ask the same question, hence the cache.
        """
        found: set[int] = set()
        for (low, high), cap, members in self._blocks(mine):
            backoff = self.isolation.required_backoff_qdb(
                mine.options[0].band, band, max(low - edges[1], edges[0] - high)
            )
            if backoff is None or (backoff > 0 and backoff > min(margin, cap - eirp)):
                found |= members
        return frozenset(found)

    def _list_blocks(
        self, mine: Domain
    ) -> tuple[tuple[tuple[int, int], int, frozenset[int]], ...]:
        """Options that isolation cannot tell apart: band edges, EIRP limit, members."""
        groups: dict[tuple[tuple[int, int], int], set[int]] = {}
        for index, option in enumerate(mine.options):
            key = self._table.edges_mhz(option), self._table.max_eirp_qdbm(option)
            groups.setdefault(key, set()).add(index)
        return tuple((edges, cap, frozenset(found)) for (edges, cap), found in groups.items())

    def loss(self, u: int, source: int, v: int, victim: int) -> int:
        """Airtime ``v`` loses on option ``victim`` to ``u`` on option ``source``."""
        weight = self.weights[u, v]
        mine, theirs = self.domains[v], self.domains[u]
        active = theirs.active[source]
        lost = weight.secondary_milli * mine.lost_secondary(victim, active)
        if mine.primary[victim] & active:
            lost += weight.primary_milli[_WIDTHS[theirs.width[source]]] * mine.size[victim]
        return lost

    def losses(self, plan: Sequence[int]) -> list[int]:
        """Total airtime each radio loses."""
        return [
            sum(self.loss(u, plan[u], v, plan[v]) for u in self.neighbors[v])
            for v in range(len(plan))
        ]

    def cost(self, plan: Sequence[int]) -> int:
        return sum(self.alone[v][o] for v, o in enumerate(plan)) + sum(self.losses(plan))

    def is_valid(self, plan: Sequence[int]) -> bool:
        """Whether the plan respects chassis isolation and the loss limit."""
        return not any(
            o in self.forbidden(v, u, plan[u])
            for v, o in enumerate(plan)
            for u in self.partners[v]
        ) and (self.limit is None or max(self.losses(plan), default=0) <= self.limit)

    def assignment(self, plan: Sequence[int]) -> dict[str, ChannelOption]:
        return {
            radio_id: domain.options[o]
            for radio_id, domain, o in zip(self.ids, self.domains, plan, strict=True)
        }

    def live_plan(self) -> list[int] | None:
        """The live options, if every radio has one and may still use it."""
        plan = []
        for radio, domain in zip(self.site.radios, self.domains, strict=True):
            if radio.live_option is None or radio.live_option not in domain.options:
                return None
            plan.append(domain.options.index(radio.live_option))
        return plan


def _domains(site: SitePlan, now: datetime) -> list[Domain]:
    """Options of each radio that are legal at its own EIRP."""
    table = load_channel_table(site.region)
    by_rule: dict[object, tuple[ChannelOption, ...]] = {}
    shared: dict[tuple[tuple[ChannelOption, ...], bool], Domain] = {}
    domains = []
    for radio in site.radios:
        rule = (radio.band, radio.can_puncture, radio.eirp_qdbm, radio.afc)
        if rule not in by_rule:
            by_rule[rule] = tuple(
                option
                for option in allowed_options(radio, site, now)
                if radio.eirp_qdbm <= table.max_eirp_qdbm(option)
            )
        options = by_rule[rule]
        if not options:
            raise RrmSolverError(f"radio {radio.radio_id!r} has no legal channel option")
        key = (options, radio.can_puncture)
        if key not in shared:
            shared[key] = _domain(options, radio)
        domains.append(shared[key])
    return domains


def _domain(options: tuple[ChannelOption, ...], radio: Radio) -> Domain:
    transmitted = [option.subchannels - option.punctured for option in options]
    return Domain(
        options=options,
        can_puncture=radio.can_puncture,
        active=tuple(sum(1 << s for s in channels) for channels in transmitted),
        primary=tuple(1 << option.primary for option in options),
        size=tuple(len(channels) for channels in transmitted),
        width=tuple(_WIDTHS.index(option.width_mhz) for option in options),
    )
