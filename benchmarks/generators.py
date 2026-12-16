"""Seeded synthetic sites for the hard RRM benchmark families.

Every site is a pure function of ``(family, n_aps, seed, bands)`` and identical
on every platform: random draws are integers, and path loss uses the
platform-independent model in ``vera_tdma.rrm.interference``.

Sites carry AP coordinates and a complete RSSI matrix. The matrix is the
"truth", path loss plus shadowing, and it overrides the planner's own model.
Nothing here is measured data, and ``src/`` never imports this module.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isqrt

from vera_tdma.rrm.channels import (
    allowed_options,
    load_channel_table,
    load_isolation_table,
)
from vera_tdma.rrm.interference import PathLossModel, path_loss_qdb
from vera_tdma.rrm.model import Band, ChannelOption, Radio, SitePlan

# Sites have no radar records or AFC grants, so any moment gives the same options.
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)

Place = tuple[int, int, int]  # x and y in decimeters, floor


@dataclass(frozen=True)
class _Layout:
    """What distinguishes one family from another."""

    places: list[Place]
    eirp_qdbm: tuple[int, int]
    duty_milli: tuple[int, int]
    shadowing_qdb: int  # standard deviation
    model: PathLossModel = PathLossModel()  # noqa: RUF009 (immutable)
    client_qdbm: tuple[int, int] | None = None
    obstacle_qdb: Callable[[Place, Place], int] = lambda _first, _second: 0


def multi_floor_office(n_aps: int, rng: random.Random) -> _Layout:
    """3 or 4 floors of 80 x 50 m, 16 dB per floor, 4 to 8 dB shadowing."""
    floors = rng.randint(3, 4)
    places: list[Place] = []
    for floor in range(floors):
        count = len(range(floor, n_aps, floors))
        places += [(x, y, floor) for x, y in _jittered_grid(rng, count, 800, 500)]
    return _Layout(places, (68, 92), (200, 800), shadowing_qdb=rng.randint(16, 32))


def auditorium(n_aps: int, rng: random.Random) -> _Layout:
    """40 to 80 APs in one open 50 x 30 m hall: almost everyone hears everyone."""
    if not 40 <= n_aps <= 80:
        raise ValueError("the auditorium family needs 40 to 80 APs")
    places = [(x, y, 0) for x, y in _jittered_grid(rng, n_aps, 500, 300)]
    open_space = PathLossModel(exponent_milli=2000)
    return _Layout(places, (68, 80), (500, 900), shadowing_qdb=8, model=open_space)


def warehouse(n_aps: int, rng: random.Random) -> _Layout:
    """Six 120 m aisles, 5 m apart, with 6 dB per rack row crossed.

    APs crowd towards the loading dock at x = 0, so degrees are uneven.
    """
    places = [
        (min(rng.randint(0, 1200), rng.randint(0, 1200)), 25 + 50 * rng.randrange(6), 0)
        for _ in range(n_aps)
    ]
    return _Layout(
        places,
        (68, 92),
        (200, 800),
        shadowing_qdb=32,
        obstacle_qdb=lambda a, b: 24 * (abs(a[1] - b[1]) // 50),
    )


def mixed_eirp_duty(n_aps: int, rng: random.Random) -> _Layout:
    """One 100 x 100 m floor, 17 to 30 dBm, and clients hearing -75 to -60 dBm."""
    places = [(x, y, 0) for x, y in _jittered_grid(rng, n_aps, 1000, 1000)]
    return _Layout(
        places, (68, 120), (100, 900), shadowing_qdb=16, client_qdbm=(-300, -240)
    )


FAMILIES: dict[str, Callable[[int, random.Random], _Layout]] = {
    "multi_floor_office": multi_floor_office,
    "auditorium": auditorium,
    "warehouse": warehouse,
    "mixed_eirp_duty": mixed_eirp_duty,
}


TRI_BAND: tuple[Band, ...] = ("2g4", "5g", "6g")


def generate_site(
    family: str,
    n_aps: int,
    seed: int,
    bands: tuple[Band, ...] = ("5g",),
    *,
    tri_band: bool = False,
) -> SitePlan:
    """Build one site with a radio per AP and band, each on a legal live option.

    ``tri_band`` gives every AP a 2.4, a 5 and a 6 GHz radio, whatever ``bands`` says.
    """
    if tri_band:
        bands = TRI_BAND
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {', '.join(FAMILIES)}")
    if n_aps < 1 or not bands:
        raise ValueError("a site needs at least one AP and one band")
    rng = random.Random(f"{family}-{n_aps}-{seed}-{','.join(bands)}")
    layout = FAMILIES[family](n_aps, rng)
    site = SitePlan(
        site_id=f"{family}-{n_aps}-{seed}",
        region="US",
        radios=(),
        ap_coordinates_m={
            f"ap{i}": (x / 10, y / 10, floor) for i, (x, y, floor) in enumerate(layout.places)
        },
    )
    radios: list[Radio] = []
    for i in range(n_aps):
        live: list[ChannelOption] = []
        for band in bands:
            radio = Radio(
                radio_id=f"ap{i}-{band}",
                ap_id=f"ap{i}",
                band=band,
                eirp_qdbm=rng.randint(*layout.eirp_qdbm),
                duty_cycle_milli=rng.randint(*layout.duty_milli),
                client_victim_qdbm=(
                    None if layout.client_qdbm is None else rng.randint(*layout.client_qdbm)
                ),
            )
            legal = [
                option
                for option in allowed_options(radio, site, NOW)
                if radio.eirp_qdbm <= load_channel_table("US").max_eirp_qdbm(option)
                and _coexists(option, live)
            ]
            live.append(legal[rng.randrange(len(legal))])
            radios.append(replace(radio, live_option=live[-1]))
    return replace(site, radios=tuple(radios), measured_rssi_qdbm=_rssi(rng, layout, radios, site))


def _rssi(
    rng: random.Random, layout: _Layout, radios: list[Radio], site: SitePlan
) -> dict[tuple[str, str], int]:
    """Power between all co-band radios. Loss is the same in both directions."""
    place = {f"ap{i}": place for i, place in enumerate(layout.places)}
    matrix: dict[tuple[str, str], int] = {}
    for i, u in enumerate(radios):
        for v in radios[i + 1 :]:
            if u.band != v.band:
                continue
            loss = (
                path_loss_qdb(
                    layout.model,
                    u.band,
                    site.ap_coordinates_m[u.ap_id],
                    site.ap_coordinates_m[v.ap_id],
                )
                + layout.obstacle_qdb(place[u.ap_id], place[v.ap_id])
                + _normal(rng, layout.shadowing_qdb)
            )
            matrix[u.radio_id, v.radio_id] = u.eirp_qdbm - loss
            matrix[v.radio_id, u.radio_id] = v.eirp_qdbm - loss
    return matrix


def _coexists(option: ChannelOption, others: list[ChannelOption]) -> bool:
    """Whether the chassis isolation table allows the options together at full power."""
    table, isolation = load_channel_table("US"), load_isolation_table()
    return all(
        isolation.required_backoff_qdb(option.band, other.band, table.gap_mhz(option, other)) == 0
        for other in others
    )


def _jittered_grid(
    rng: random.Random, count: int, width: int, depth: int
) -> list[tuple[int, int]]:
    """Spread ``count`` points over a rectangle, each off its grid cell's center."""
    columns = max(isqrt(count * width // depth), 1)
    rows = max(-(-count // columns), 1)
    cell_x, cell_y = width // columns, depth // rows
    return [
        (
            cell_x * (i % columns) + cell_x // 2 + rng.randint(-cell_x // 4, cell_x // 4),
            cell_y * (i // columns) + cell_y // 2 + rng.randint(-cell_y // 4, cell_y // 4),
        )
        for i in range(count)
    ]


def _normal(rng: random.Random, deviation: int) -> int:
    """Nearly normal integer noise: ``random.gauss`` may differ between platforms.

    The sum of 12 uniform draws has a standard deviation of one draw's range.
    """
    total = sum(rng.randint(0, 1000) for _ in range(12)) - 6000
    return (2 * total * deviation + 1000) // 2000
