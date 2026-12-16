"""Channel tables, the options a radio may legally use, and chassis isolation.

Regulatory checks apply to the whole bonding block, including any punctured
part. A block touching a channel under radar non-occupancy is therefore removed
rather than rescued by puncturing.
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from importlib import resources
from types import MappingProxyType
from typing import Any, get_args

import yaml

from .model import BANDS, Band, ChannelOption, PowerMode, Radio, SitePlan, WidthMhz, utc

SUBCHANNEL_MHZ = 20


@dataclass(frozen=True)
class Subchannel:
    """One 20 MHz channel and the rules of the sub-band it belongs to."""

    center_mhz: int
    segment: str
    dfs: bool
    standard_power: bool


@dataclass(frozen=True)
class ChannelTable:
    """Channels of one region and every option they allow, sorted."""

    region: str
    subchannels: Mapping[Band, Mapping[int, Subchannel]]
    options: Mapping[Band, tuple[ChannelOption, ...]]
    # The same options for fast lookup, and the distinct blocks they use.
    option_sets: Mapping[Band, frozenset[ChannelOption]]
    blocks: Mapping[Band, frozenset[frozenset[int]]]
    eirp_limits_qdbm: Mapping[str, Any]

    def max_eirp_qdbm(self, option: ChannelOption) -> int:
        """Regulatory EIRP limit; a block across sub-bands takes the lowest.

        An AFC grant can lower the standard-power limit further.
        """
        if option.power_mode == "SP":
            standard_power: int = self.eirp_limits_qdbm["standard_power"]
            return standard_power
        if option.power_mode == "LPI":
            transmitted = len(option.subchannels - option.punctured) * SUBCHANNEL_MHZ
            low_power: int = self.eirp_limits_qdbm["low_power_indoor"][transmitted]
            return low_power
        by_segment: Mapping[str, int] = self.eirp_limits_qdbm["segments"]
        return min(
            by_segment[self.subchannels[option.band][s].segment] for s in option.subchannels
        )

    def edges_mhz(self, option: ChannelOption) -> tuple[int, int]:
        """Lowest and highest frequency of the option's whole block."""
        centers = [self.subchannels[option.band][s].center_mhz for s in option.subchannels]
        return min(centers) - SUBCHANNEL_MHZ // 2, max(centers) + SUBCHANNEL_MHZ // 2

    def gap_mhz(self, first: ChannelOption, second: ChannelOption) -> int:
        """Distance between the nearest block edges; negative when they overlap."""
        first_low, first_high = self.edges_mhz(first)
        second_low, second_high = self.edges_mhz(second)
        return max(first_low - second_high, second_low - first_high)


@dataclass(frozen=True)
class IsolationRule:
    """Limits for two radios in one chassis; see ``data/isolation_default.yaml``."""

    min_gap_mhz: int
    reduced_min_gap_mhz: int | None = None
    max_eirp_backoff_qdb: int = 0


@dataclass(frozen=True)
class IsolationTable:
    """Isolation rules of one product, by alphabetically ordered band pair."""

    sku: str
    rules: Mapping[tuple[Band, Band], IsolationRule]

    def rule(self, first: Band, second: Band) -> IsolationRule | None:
        return self.rules.get((first, second) if first <= second else (second, first))

    def required_backoff_qdb(self, first: Band, second: Band, gap_mhz: int) -> int | None:
        """Power cut the pair needs: 0 for none, ``None`` if it is forbidden."""
        rule = self.rule(first, second)
        if rule is None:
            raise ValueError(f"isolation table {self.sku!r} has no rule for {first} with {second}")
        if gap_mhz >= rule.min_gap_mhz:
            return 0
        if rule.reduced_min_gap_mhz is not None and gap_mhz >= rule.reduced_min_gap_mhz:
            return rule.max_eirp_backoff_qdb
        return None


def allowed_options(radio: Radio, site: SitePlan, now: datetime) -> tuple[ChannelOption, ...]:
    """Return every option ``radio`` may legally use at ``now``, sorted.

    * Punctured options need ``radio.can_puncture``.
    * A block with a channel under DFS non-occupancy is excluded until it ends.
    * At 6 GHz low-power indoor options are always offered. Standard power is
      added where one unexpired AFC grant covers the whole block and allows the
      radio's EIRP.

    Not checked here: the regulatory EIRP limits (``ChannelTable.max_eirp_qdbm``)
    and chassis isolation, which depends on the other radios. The verifier
    checks both.
    """
    now = utc(now, "now")
    table = load_channel_table(site.region)
    blocked = {s for s, until in site.dfs_non_occupancy_until.items() if now < until}
    granted = [
        grant.subchannels
        for grant in radio.afc
        if now < grant.expires_at and radio.eirp_qdbm <= grant.max_eirp_qdbm
    ]
    return tuple(
        option
        for option in table.options[radio.band]
        if (radio.can_puncture or not option.punctured)
        and not (option.band == "5g" and option.subchannels & blocked)
        and (
            option.power_mode != "SP"
            or any(option.subchannels <= subchannels for subchannels in granted)
        )
    )


@cache
def load_channel_table(region: str) -> ChannelTable:
    """Load ``data/channels_<region>.yaml`` and build all of its options."""
    data = load_table("channels", region)
    subchannels: dict[Band, dict[int, Subchannel]] = {band: {} for band in BANDS}
    for segment, centers in data["subchannels"].items():
        rules = data["segments"][segment]
        for number, center in centers.items():
            if number in subchannels[rules["band"]]:
                raise ValueError(f"channel {number} is listed twice")
            subchannels[rules["band"]][number] = Subchannel(
                center_mhz=center,
                segment=segment,
                dfs=rules.get("dfs", False),
                standard_power=rules.get("standard_power", False),
            )
    patterns = load_table("puncturing", "80211be")
    options = {
        band: tuple(
            sorted(
                _options(band, channels, data["blocks"].get(band, {}), patterns),
                key=lambda option: option.sort_key,
            )
        )
        for band, channels in subchannels.items()
    }
    return ChannelTable(
        region=region,
        subchannels=MappingProxyType(
            {band: MappingProxyType(channels) for band, channels in subchannels.items()}
        ),
        options=MappingProxyType(options),
        option_sets=MappingProxyType({band: frozenset(found) for band, found in options.items()}),
        blocks=MappingProxyType(
            {band: frozenset(o.subchannels for o in found) for band, found in options.items()}
        ),
        eirp_limits_qdbm=MappingProxyType(data["eirp_limits_qdbm"]),
    )


@cache
def load_isolation_table(sku: str = "default") -> IsolationTable:
    """Load ``data/isolation_<sku>.yaml``."""
    return parse_isolation_table(sku, load_table("isolation", sku))


def parse_isolation_table(sku: str, data: Mapping[str, Any]) -> IsolationTable:
    """Validate isolation data in the format of ``data/isolation_default.yaml``."""
    rules: dict[tuple[Band, Band], IsolationRule] = {}
    for entry in data["rules"]:
        first, second = sorted(entry["bands"])
        where = f"isolation table {sku!r}, {first} with {second}"
        if first not in BANDS or second not in BANDS:
            raise ValueError(f"{where}: unknown band")
        if (first, second) in rules:
            raise ValueError(f"{where}: listed twice")
        reduced = entry.get("reduced", {})
        rule = IsolationRule(
            min_gap_mhz=entry["min_gap_mhz"],
            reduced_min_gap_mhz=reduced.get("min_gap_mhz"),
            max_eirp_backoff_qdb=reduced.get("max_eirp_backoff_qdb", 0),
        )
        numbers = (rule.min_gap_mhz, rule.reduced_min_gap_mhz or 0, rule.max_eirp_backoff_qdb)
        if any(type(number) is not int for number in numbers):
            raise ValueError(f"{where}: gaps and backoff must be integers")
        if reduced and not (
            rule.reduced_min_gap_mhz is not None
            and rule.reduced_min_gap_mhz < rule.min_gap_mhz
            and rule.max_eirp_backoff_qdb > 0
        ):
            raise ValueError(f"{where}: a reduced tier needs a smaller gap and a backoff")
        rules[first, second] = rule
    return IsolationTable(sku=sku, rules=MappingProxyType(rules))


def _options(
    band: Band,
    channels: Mapping[int, Subchannel],
    first_channels: Mapping[int, list[int]],
    patterns: Mapping[int, list[list[int]]],
) -> Iterator[ChannelOption]:
    """Every block with every usable puncturing pattern, primary and power mode."""
    by_center = {channel.center_mhz: number for number, channel in channels.items()}
    for width in get_args(WidthMhz):
        starts = sorted(channels) if width == SUBCHANNEL_MHZ else first_channels.get(width, [])
        for start in starts:
            lowest = channels[start].center_mhz
            # A block that runs past the listed channels is a KeyError here.
            block = [by_center[lowest + offset] for offset in range(0, width, SUBCHANNEL_MHZ)]
            members = [channels[number] for number in block]
            modes: tuple[PowerMode, ...] = ("NA",)
            if band == "6g":
                modes = ("LPI", "SP") if all(m.standard_power for m in members) else ("LPI",)
            for pattern in ([], *patterns.get(width, [])):
                punctured = frozenset(block[position] for position in pattern)
                for primary in block:
                    if primary in punctured:
                        continue
                    for mode in modes:
                        yield ChannelOption(
                            band=band,
                            width_mhz=width,
                            subchannels=frozenset(block),
                            primary=primary,
                            punctured=punctured,
                            dfs=any(m.dfs for m in members),
                            power_mode=mode,
                        )


def load_table(kind: str, name: str) -> Any:
    """Read ``data/<kind>_<name>.yaml`` from the installed package."""
    # The name may come from a site file, so it must not be able to form a path.
    if re.fullmatch(r"[A-Za-z0-9_-]+", name):
        source = resources.files("vera_tdma.rrm") / "data" / f"{kind}_{name.lower()}.yaml"
        if source.is_file():
            return yaml.safe_load(source.read_text(encoding="utf-8"))
    raise ValueError(f"no {kind} table named {name!r}")
