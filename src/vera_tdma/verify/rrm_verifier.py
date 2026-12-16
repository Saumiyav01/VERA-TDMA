"""Independent audit of an RRM plan: every rule and the exact cost.

The verifier never trusts an option's own flags or the planner's bookkeeping. It
works from the region's channel table and the site data, and it shares no code
with ``rrm.objective`` or any solver. It does share the per-pair weights of
``rrm.interference``, but evaluates every pair instead of relying on the
distance filter.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from functools import lru_cache
from itertools import combinations

from ..rrm.channels import (
    ChannelTable,
    IsolationTable,
    load_channel_table,
    load_isolation_table,
)
from ..rrm.interference import DEFAULT_PATH_LOSS, PathLossModel, build_interference
from ..rrm.model import ChannelOption, Radio, RrmWeights, SitePlan, Violation, utc

MISSING_ASSIGNMENT = "MISSING_ASSIGNMENT"
UNKNOWN_RADIO = "UNKNOWN_RADIO"
WRONG_BAND = "WRONG_BAND"
INVALID_OPTION = "INVALID_OPTION"
PUNCTURING_UNSUPPORTED = "PUNCTURING_UNSUPPORTED"
DFS_NON_OCCUPANCY = "DFS_NON_OCCUPANCY"
SP_NOT_PERMITTED = "SP_NOT_PERMITTED"
AFC_NO_GRANT = "AFC_NO_GRANT"
AFC_GRANT_EXPIRED = "AFC_GRANT_EXPIRED"
AFC_EIRP_EXCEEDED = "AFC_EIRP_EXCEEDED"
EIRP_OVER_CAP = "EIRP_OVER_CAP"
CHASSIS_ISOLATION = "CHASSIS_ISOLATION"
RADIO_LOSS_EXCEEDED = "RADIO_LOSS_EXCEEDED"


@dataclass(frozen=True)
class RrmVerificationResult:
    """Violations found, and the exact cost in 20 MHz-equivalent milli-airtime.

    The cost is ``interference - width_reward + churn``. All cost fields are
    ``None`` unless every radio has an option that exists in its band, because
    the cost of an incomplete plan would look better than it is.
    """

    violations: tuple[Violation, ...]
    cost_milli: int | None = None
    width_reward_milli: int | None = None
    churn_milli: int | None = None
    radio_loss_milli: Mapping[str, int] | None = None

    @property
    def valid(self) -> bool:
        return not self.violations


def verify_rrm_plan(
    site: SitePlan,
    assignment: Mapping[str, ChannelOption],
    now: datetime,
    weights: RrmWeights,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    isolation: IsolationTable | None = None,
) -> RrmVerificationResult:
    """Check ``assignment`` against every rule and recompute its cost.

    Without ``isolation`` the packaged table of the site's SKU applies.

    Raises ``ValueError`` if the site itself cannot be evaluated: an unknown
    region or SKU, or a radio without any interference data.
    """
    now = utc(now, "now")
    table = load_channel_table(site.region)
    violations: list[Violation] = []
    usable: dict[str, ChannelOption] = {}
    for radio in site.radios:
        option = assignment.get(radio.radio_id)
        if option is None:
            violations.append(_violation(MISSING_ASSIGNMENT, radio, "no channel option assigned"))
            continue
        if option.band != radio.band:
            violations.append(
                _violation(WRONG_BAND, radio, f"a {radio.band} radio was assigned {option.band}")
            )
            continue
        violations += _option_violations(radio, option, site, table, now)
        if _in_table(table, option):
            usable[radio.radio_id] = option
    known = {radio.radio_id for radio in site.radios}
    for radio_id in sorted(set(assignment) - known):
        violations.append(Violation(UNKNOWN_RADIO, radio_id, "not a radio of this site"))
    violations += _isolation_violations(
        site, usable, table, isolation or load_isolation_table(site.sku)
    )

    if len(usable) < len(site.radios):
        return RrmVerificationResult(tuple(violations))

    losses = _radio_losses(site, usable, table, model)
    limit = weights.max_radio_loss_milli
    if limit is not None:
        for radio in site.radios:
            loss = losses[radio.radio_id]
            if loss > limit:
                violations.append(
                    _violation(
                        RADIO_LOSS_EXCEEDED,
                        radio,
                        f"loses {loss} milli-airtime, above the limit of {limit}",
                        loss_milli=loss,
                        limit_milli=limit,
                    )
                )
    reward = churn = 0
    for radio in site.radios:
        option = usable[radio.radio_id]
        active = len(option.subchannels - option.punctured)
        reward += _width_reward(weights.beta_milli[radio.band], active)
        live = radio.live_option
        if live is not None and live.sort_key != option.sort_key:
            churn += weights.lambda_v_milli
    return RrmVerificationResult(
        violations=tuple(violations),
        cost_milli=sum(losses.values()) - reward + churn,
        width_reward_milli=reward,
        churn_milli=churn,
        radio_loss_milli=losses,
    )


@lru_cache(maxsize=4096)
def _width_reward(beta_milli: int, active_subchannels: int) -> int:
    """``beta * log2(active subchannels)``; punctured ones earn nothing."""
    with localcontext(Context(prec=40)):
        doublings = Decimal(active_subchannels).ln() / Decimal(2).ln()
        return int((beta_milli * doublings).to_integral_value(ROUND_HALF_EVEN))


def _violation(code: str, radio: Radio, message: str, **details: object) -> Violation:
    return Violation(code, radio.radio_id, message, {k: str(v) for k, v in details.items()})


def _in_table(table: ChannelTable, option: ChannelOption) -> bool:
    return option in table.option_sets[option.band]


def _option_violations(
    radio: Radio, option: ChannelOption, site: SitePlan, table: ChannelTable, now: datetime
) -> Iterator[Violation]:
    """Rules that concern one radio. Each is checked on its own."""
    if not _in_table(table, option):
        yield _violation(
            INVALID_OPTION,
            radio,
            f"{site.region} has no such {option.width_mhz} MHz option",
            primary=option.primary,
            subchannels=sorted(option.subchannels),
            punctured=sorted(option.punctured),
        )
    if option.punctured and not radio.can_puncture:
        yield _violation(PUNCTURING_UNSUPPORTED, radio, "this radio cannot puncture")

    if option.band == "5g":
        # The whole block counts: puncturing does not rescue it (decision 001).
        for channel in sorted(option.subchannels):
            until = site.dfs_non_occupancy_until.get(channel)
            if until is not None and now < until:
                yield _violation(
                    DFS_NON_OCCUPANCY,
                    radio,
                    f"channel {channel} is under radar non-occupancy",
                    channel=channel,
                    until=until.isoformat(),
                )
    if option.power_mode == "SP":
        yield from _standard_power_violations(radio, option, table, now)

    # An option outside the table has no limit to look up; it is rejected above.
    if _in_table(table, option):
        cap = table.max_eirp_qdbm(option)
        if radio.eirp_qdbm > cap:
            yield _violation(
                EIRP_OVER_CAP,
                radio,
                f"{radio.eirp_qdbm / 4:.2f} dBm EIRP exceeds the {cap / 4:.2f} dBm limit",
                eirp_qdbm=radio.eirp_qdbm,
                max_eirp_qdbm=cap,
            )


def _standard_power_violations(
    radio: Radio, option: ChannelOption, table: ChannelTable, now: datetime
) -> Iterator[Violation]:
    for channel in sorted(option.subchannels):
        entry = table.subchannels[option.band].get(channel)
        if entry is None or not entry.standard_power:
            yield _violation(
                SP_NOT_PERMITTED, radio, f"no standard power on channel {channel}", channel=channel
            )
            return
    # One grant must do it all; report the furthest any grant gets.
    covering = [grant for grant in radio.afc if option.subchannels <= grant.subchannels]
    current = [grant for grant in covering if now < grant.expires_at]
    if not covering:
        yield _violation(AFC_NO_GRANT, radio, "no single AFC grant covers the block")
    elif not current:
        yield _violation(AFC_GRANT_EXPIRED, radio, "every AFC grant for the block has expired")
    else:
        granted = max(grant.max_eirp_qdbm for grant in current)
        if radio.eirp_qdbm > granted:
            yield _violation(
                AFC_EIRP_EXCEEDED,
                radio,
                f"{radio.eirp_qdbm / 4:.2f} dBm EIRP exceeds the granted {granted / 4:.2f} dBm",
                eirp_qdbm=radio.eirp_qdbm,
                max_eirp_qdbm=granted,
            )


def _isolation_violations(
    site: SitePlan,
    usable: Mapping[str, ChannelOption],
    table: ChannelTable,
    isolation: IsolationTable,
) -> Iterator[Violation]:
    """Pairs of radios in one chassis. In a reduced tier both must back off.

    The backoff counts from the EIRP limit of each radio's own option.
    """
    for first, second in combinations(site.radios, 2):
        if first.ap_id != second.ap_id:
            continue
        if first.radio_id not in usable or second.radio_id not in usable:
            continue
        options = usable[first.radio_id], usable[second.radio_id]
        gap = table.gap_mhz(*options)
        if isolation.rule(first.band, second.band) is None:
            yield _violation(
                CHASSIS_ISOLATION,
                first,
                f"SKU {isolation.sku} has no isolation rule for {first.band} with {second.band}",
                other=second.radio_id,
            )
            continue
        backoff = isolation.required_backoff_qdb(first.band, second.band, gap)
        if backoff is None:
            yield _violation(
                CHASSIS_ISOLATION,
                first,
                f"only {gap} MHz from {second.radio_id} in the same chassis",
                other=second.radio_id,
                gap_mhz=gap,
            )
        elif backoff > 0:
            for radio, option in zip((first, second), options, strict=True):
                allowed = table.max_eirp_qdbm(option) - backoff
                if radio.eirp_qdbm > allowed:
                    yield _violation(
                        CHASSIS_ISOLATION,
                        radio,
                        f"a {gap} MHz gap in the chassis limits EIRP to {allowed / 4:.2f} dBm",
                        gap_mhz=gap,
                        eirp_qdbm=radio.eirp_qdbm,
                        max_eirp_qdbm=allowed,
                    )


def _radio_losses(
    site: SitePlan,
    options: Mapping[str, ChannelOption],
    table: ChannelTable,
    model: PathLossModel,
) -> dict[str, int]:
    """Airtime each radio loses to all others, in milli 20 MHz-equivalents."""
    graph = build_interference(site, model, check_all_pairs=True)
    losses = dict.fromkeys((radio.radio_id for radio in site.radios), 0)
    victims = {radio.radio_id: radio for radio in site.radios}
    for source, victim in graph.weights:
        u, v = options[source], options[victim]
        mine = v.subchannels - v.punctured
        hit = mine & (u.subchannels - u.punctured)
        if v.primary in hit:
            losses[victim] += len(mine) * graph.primary_milli(source, victim, u.width_mhz)
        secondary_hit = hit - {v.primary}
        if not secondary_hit:
            continue
        if victims[victim].can_puncture:
            lost = len(secondary_hit)
        else:
            lost = len(mine) - _fallback_size(table, v, mine - secondary_hit)
        losses[victim] += lost * graph.secondary_milli(source, victim)
    return losses


def _fallback_size(table: ChannelTable, option: ChannelOption, clear: frozenset[int]) -> int:
    """Subchannels in the widest real block that is clear and holds the primary.

    A single 20 MHz channel, the primary itself, always remains.
    """
    return max(
        len(block)
        for block in table.blocks[option.band]
        if option.primary in block and block <= clear
    )
