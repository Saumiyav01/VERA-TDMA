"""RRM data model, US channel tables, legal options and chassis isolation."""

import json
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from vera_tdma.rrm.channels import (
    allowed_options,
    load_channel_table,
    load_isolation_table,
    parse_isolation_table,
)
from vera_tdma.rrm.model import (
    AfcGrant,
    ChannelOption,
    PlanResult,
    Radio,
    SitePlan,
    Violation,
)

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
TICK = timedelta(microseconds=1)
US = load_channel_table("US")
U_NII_5 = frozenset(range(1, 94, 4))
U_NII_7 = frozenset(range(117, 182, 4))

BLOCK_80 = ChannelOption("5g", 80, frozenset({52, 56, 60, 64}), 60, frozenset({52}), dfs=True)


def radio(band="5g", **values):
    return Radio(**{"radio_id": "r1", "ap_id": "ap1", "band": band, "eirp_qdbm": 80, **values})


def options(device, **site):
    return allowed_options(device, SitePlan("s", "US", (device,), **site), NOW)


def blocks_per_width(found):
    return Counter(width for width, _ in {(o.width_mhz, o.subchannels) for o in found})


# --- Channel tables -------------------------------------------------------


@pytest.mark.parametrize(
    ("band", "blocks", "with_primaries"),
    [
        ("2g4", {20: 3}, 3),
        ("5g", {20: 25, 40: 12, 80: 6, 160: 2}, 25 + 24 + 24 + 16),
        ("6g", {20: 59, 40: 29, 80: 14, 160: 7, 320: 6}, 59 + 58 + 56 + 56 + 96),
    ],
)
def test_block_counts_per_width(band, blocks, with_primaries):
    found = options(radio(band))
    assert not any(o.punctured for o in found)
    assert blocks_per_width(found) == blocks
    assert sum(blocks.values()) == {"2g4": 3, "5g": 45, "6g": 115}[band]
    # Each block is offered once for every primary it could have.
    assert len(found) == len(set(found)) == with_primaries
    assert {o.power_mode for o in found} == {"LPI" if band == "6g" else "NA"}


def test_every_block_is_contiguous_and_offers_every_primary():
    for band, found in US.options.items():
        primaries = {}
        for option in found:
            centers = sorted(US.subchannels[band][s].center_mhz for s in option.subchannels)
            first = centers[0]
            assert centers == list(range(first, first + option.width_mhz, 20))
            if not option.punctured:
                primaries.setdefault(option.subchannels, set()).add(option.primary)
        assert all(block == found for block, found in primaries.items())


def test_center_frequencies_and_segments():
    expected = {
        "2g4": {1: (2412, "ISM-2G4"), 6: (2437, "ISM-2G4"), 11: (2462, "ISM-2G4")},
        "5g": {
            36: (5180, "U-NII-1"),
            64: (5320, "U-NII-2A"),
            100: (5500, "U-NII-2C"),
            144: (5720, "U-NII-2C"),
            165: (5825, "U-NII-3"),
        },
        "6g": {
            1: (5955, "U-NII-5"),
            93: (6415, "U-NII-5"),
            97: (6435, "U-NII-6"),
            117: (6535, "U-NII-7"),
            181: (6855, "U-NII-7"),
            185: (6875, "U-NII-8"),
            233: (7115, "U-NII-8"),
        },
    }
    for band, channels in expected.items():
        for number, (center, segment) in channels.items():
            channel = US.subchannels[band][number]
            assert (channel.center_mhz, channel.segment) == (center, segment)
    bases = {"2g4": 2407, "5g": 5000, "6g": 5950}
    for band, table in US.subchannels.items():
        assert all(c.center_mhz == bases[band] + 5 * number for number, c in table.items())


def test_dfs_follows_the_band_edges():
    for option in US.options["5g"]:
        low, high = US.edges_mhz(option)
        in_radar_band = (low < 5350 and high > 5250) or (low < 5725 and high > 5470)
        assert option.dfs == in_radar_band
    assert not any(o.dfs for band in ("2g4", "6g") for o in US.options[band])


def test_standard_power_options_stay_inside_u_nii_5_and_7():
    for option in US.options["6g"]:
        if option.power_mode == "SP":
            low, high = US.edges_mhz(option)
            assert (5925 <= low and high <= 6425) or (6525 <= low and high <= 6875)
    offered = {(o.width_mhz, o.subchannels) for o in US.options["6g"] if o.power_mode == "SP"}
    eligible = {
        (o.width_mhz, o.subchannels)
        for o in US.options["6g"]
        if o.subchannels <= U_NII_5 or o.subchannels <= U_NII_7
    }
    assert offered == eligible


def test_puncturing_patterns():
    found = options(radio("5g", can_puncture=True)) + options(radio("6g", can_puncture=True))
    patterns = {}
    for option in found:
        assert option.primary not in option.punctured
        if option.punctured:
            block = sorted(option.subchannels)
            positions = tuple(block.index(s) for s in sorted(option.punctured))
            patterns.setdefault(option.width_mhz, set()).add(positions)
    pairs = {(i, i + 1) for i in range(0, 8, 2)}
    assert patterns[80] == {(i,) for i in range(4)}
    assert patterns[160] == {(i,) for i in range(8)} | pairs

    forties = [(i, i + 1) for i in range(0, 16, 2)]
    eighties = [tuple(range(i, i + 4)) for i in range(0, 16, 4)]
    both = {
        tuple(sorted(forty + eighty))
        for eighty in (eighties[0], eighties[3])
        for forty in forties
        if not set(forty) & set(eighty)
    }
    assert len(both) == 12
    assert patterns[320] == set(forties) | set(eighties) | both
    assert set(patterns) == {80, 160, 320}


def test_puncturing_needs_a_capable_radio_and_only_adds_options():
    for band, extra in (("2g4", 0), ("5g", 6 * 4 * 3 + 2 * 8 * 10)):
        plain, capable = options(radio(band)), options(radio(band, can_puncture=True))
        assert set(plain) == {o for o in capable if not o.punctured}
        assert len(capable) - len(plain) == extra


def test_options_are_sorted_and_repeatable():
    found = options(radio("6g", can_puncture=True))
    assert list(found) == sorted(found, key=lambda o: o.sort_key)
    assert len({o.sort_key for o in found}) == len(found)
    load_channel_table.cache_clear()
    assert options(radio("6g", can_puncture=True)) == found


@pytest.mark.parametrize("region", ["XX", "", "../channels_us", "us/..", "us.yaml"])
def test_unknown_region_is_an_error(region):
    with pytest.raises(ValueError, match="no channels table"):
        load_channel_table(region)


# --- DFS and AFC ----------------------------------------------------------


def test_dfs_non_occupancy_removes_every_block_touching_the_channel():
    device = radio(can_puncture=True)
    everything = options(device)
    during = options(device, dfs_non_occupancy_until={60: NOW + TICK})
    assert set(during) == {o for o in everything if 60 not in o.subchannels}
    assert blocks_per_width(during) == {20: 24, 40: 11, 80: 5, 160: 1}
    # The period ends exactly at the recorded time.
    assert options(device, dfs_non_occupancy_until={60: NOW}) == everything


def test_dfs_non_occupancy_does_not_leak_into_other_bands():
    # Channel 1 and 149 exist at 6 GHz too, where the 5 GHz record means nothing.
    blocked = {1: NOW + HOUR, 149: NOW + HOUR}
    for band in ("2g4", "6g"):
        assert options(radio(band), dfs_non_occupancy_until=blocked) == options(radio(band))


def standard_power(*grants, **values):
    device = radio("6g", afc=grants, **values)
    found = options(device)
    low_power = tuple(o for o in found if o.power_mode == "LPI")
    assert low_power == options(radio("6g", **values))  # grants never affect LPI
    return {o for o in found if o.power_mode == "SP"}


def test_standard_power_needs_a_valid_grant():
    everywhere = U_NII_5 | U_NII_7
    assert standard_power() == set()
    granted = standard_power(AfcGrant(everywhere, 80, NOW + TICK))
    assert granted == {o for o in US.options["6g"] if o.power_mode == "SP" and not o.punctured}
    assert standard_power(AfcGrant(everywhere, 80, NOW)) == set()  # expired
    assert standard_power(AfcGrant(everywhere, 79, NOW + HOUR)) == set()  # 0.25 dB short


def test_a_grant_cannot_open_other_sub_bands():
    all_channels = frozenset(US.subchannels["6g"])
    for option in standard_power(AfcGrant(all_channels, 144, NOW + HOUR)):
        assert option.subchannels <= U_NII_5 or option.subchannels <= U_NII_7


def test_one_grant_must_cover_the_whole_block():
    later = NOW + HOUR
    found = standard_power(AfcGrant(frozenset({1, 5, 9}), 80, later), can_puncture=True)
    assert blocks_per_width(found) == {20: 3, 40: 1}
    split = standard_power(
        AfcGrant(frozenset({1}), 80, later), AfcGrant(frozenset({5}), 80, later)
    )
    assert blocks_per_width(split) == {20: 2}


def test_now_must_be_utc():
    site = SitePlan("s", "US", ())
    for wrong in (NOW.replace(tzinfo=None), NOW.astimezone(timezone(HOUR))):
        with pytest.raises(ValueError, match="UTC"):
            allowed_options(radio(), site, wrong)


# --- Chassis isolation ----------------------------------------------------


def block(band, width, primary):
    return next(
        o
        for o in US.options[band]
        if (o.width_mhz, o.primary, o.punctured) == (width, primary, frozenset())
    )


def test_gap_is_measured_between_block_edges():
    assert US.edges_mhz(block("5g", 80, 149)) == (5735, 5815)
    assert US.gap_mhz(block("5g", 20, 165), block("6g", 20, 1)) == 5945 - 5835
    assert US.gap_mhz(block("6g", 160, 13), block("5g", 80, 157)) == 5945 - 5815
    assert US.gap_mhz(block("5g", 20, 36), block("5g", 20, 40)) == 0
    assert US.gap_mhz(block("5g", 80, 36), block("5g", 20, 40)) < 0


def test_default_isolation_table_has_all_three_outcomes():
    table = load_isolation_table()
    assert table == load_isolation_table("default")
    outcomes = {gap: table.required_backoff_qdb("5g", "6g", gap) for gap in (300, 299, 160, 159)}
    assert outcomes == {300: 0, 299: 24, 160: 24, 159: None}
    assert table.required_backoff_qdb("6g", "5g", 160) == 24  # order does not matter
    for other in ("5g", "6g"):
        assert table.required_backoff_qdb("2g4", other, 2000) == 0


def test_isolation_never_guesses():
    with pytest.raises(ValueError, match="no rule for 5g with 5g"):
        load_isolation_table().required_backoff_qdb("5g", "5g", 500)
    with pytest.raises(ValueError, match="no isolation table"):
        load_isolation_table("../isolation_default")


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        ([{"bands": ["5g", "60g"], "min_gap_mhz": 1}], "unknown band"),
        ([{"bands": ["5g", "6g"], "min_gap_mhz": 1}, {"bands": ["6g", "5g"], "min_gap_mhz": 2}], "twice"),
        (
            [{"bands": ["5g", "6g"], "min_gap_mhz": 100, "reduced": {"min_gap_mhz": 100, "max_eirp_backoff_qdb": 4}}],
            "smaller gap",
        ),
        ([{"bands": ["5g", "6g"], "min_gap_mhz": 100, "reduced": {"min_gap_mhz": 50}}], "backoff"),
    ],
)
def test_bad_isolation_rules_are_rejected(rules, message):
    with pytest.raises(ValueError, match=message):
        parse_isolation_table("test", {"rules": rules})


# --- Models ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"primary": 36}, "one of the subchannels"),
        ({"primary": 52}, "not be punctured"),
        ({"punctured": frozenset({36})}, "proper subset"),
        ({"width_mhz": 40}, "exactly"),
        ({"width_mhz": 60}, "width_mhz must be one of"),
        ({"width_mhz": 80.0}, "integer"),
        ({"band": "5"}, "band"),
        ({"power_mode": "VLP"}, "power_mode"),
        ({"dfs": 1}, "boolean"),
        ({"subchannels": {52, 56, 60, 64}}, "frozenset"),
    ],
)
def test_channel_option_invariants(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(BLOCK_80, **changes)


def test_channel_option_sort_key():
    assert BLOCK_80.sort_key == ("5g", 80, 60, (52, 56, 60, 64), (52,), "NA")


@pytest.mark.parametrize(
    "build",
    [
        lambda: AfcGrant(frozenset({1}), 80, datetime(2026, 1, 1)),
        lambda: AfcGrant(frozenset({1}), 80, NOW.astimezone(timezone(HOUR))),
        lambda: AfcGrant(frozenset(), 80, NOW),
        lambda: AfcGrant(frozenset({1}), 80.5, NOW),
        lambda: radio(eirp_qdbm=20.0),
        lambda: radio(eirp_qdbm=True),
        lambda: radio(duty_cycle_milli=1001),
        lambda: radio("6g", live_option=BLOCK_80),
        lambda: radio(radio_id=""),
        lambda: SitePlan("s", "US", (radio(), radio())),
        lambda: SitePlan("s", "US", (), {("a", "a"): -200}),
        lambda: SitePlan("s", "US", (), {}, {52: datetime(2026, 1, 1)}),
        lambda: Violation("DFS", "r1", "m", {"channel": 52}),
    ],
)
def test_invalid_values_are_rejected(build):
    with pytest.raises(ValueError):
        build()


def example_site():
    return SitePlan(
        site_id="büro",
        region="US",
        radios=(
            radio(radio_id="r10", live_option=BLOCK_80, can_puncture=True, client_victim_qdbm=-260),
            radio("6g", radio_id="r2", afc=(AfcGrant(U_NII_5, 144, NOW + TICK),)),
        ),
        measured_rssi_qdbm={("r2", "r10"): -300, ("r10", "r2"): -328},
        dfs_non_occupancy_until={100: NOW, 52: NOW + HOUR},
        sku="default",
    )


def example_result():
    return PlanResult(
        status="PUBLISHED",
        assignment={"r2": block("6g", 160, 5), "r10": BLOCK_80},
        cost_milli=-1200,
        live_cost_milli=None,
        heuristic_cost_milli=-1100,
        proven_bound_milli=-1500,
        manifest_sha256="0" * 64,
        violations=(Violation("DFS_NON_OCCUPANCY", "r2", "radar", {"b": "2", "a": "1"}),),
    )


@pytest.mark.parametrize(
    "value",
    [BLOCK_80, AfcGrant(U_NII_7, 144, NOW + TICK), radio(), example_site(), example_result()]
    + list(example_result().violations),
    ids=lambda value: type(value).__name__,
)
def test_json_round_trip(value):
    kind = type(value)
    text = value.to_json()
    assert kind.from_json(text) == value
    assert kind.from_dict(value.to_dict()) == value
    assert kind.from_json(text).to_json() == text
    assert text == json.dumps(
        json.loads(text), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def test_json_does_not_depend_on_input_order():
    site = example_site()
    shuffled = replace(
        site,
        radios=site.radios[::-1],
        measured_rssi_qdbm=dict(reversed(site.measured_rssi_qdbm.items())),
        dfs_non_occupancy_until=dict(reversed(site.dfs_non_occupancy_until.items())),
    )
    assert shuffled.to_json() == site.to_json()
    assert [r.radio_id for r in site.radios] == ["r2", "r10"]


def test_json_defaults_zulu_time_and_strict_fields():
    minimal = {"radio_id": "r1", "ap_id": "ap1", "band": "5g", "eirp_qdbm": 80}
    assert Radio.from_dict(minimal) == radio()
    grant = {"subchannels": [1], "max_eirp_qdbm": 80, "expires_at": "2026-12-16T12:00:00Z"}
    assert AfcGrant.from_dict(grant).expires_at == NOW
    for bad, message in (
        ({**minimal, "erip": 1}, "unknown field"),
        ({"radio_id": "r1"}, "missing field"),
        ({**minimal, "eirp_qdbm": 80.0}, "integer"),
        ({**minimal, "afc": {}}, "list"),
        ([], "mapping"),
    ):
        with pytest.raises(ValueError, match=message):
            Radio.from_dict(bad)
    with pytest.raises(ValueError, match="ISO 8601"):
        AfcGrant.from_dict({**grant, "expires_at": "tomorrow"})
    with pytest.raises(ValueError, match="UTC"):
        AfcGrant.from_dict({**grant, "expires_at": "2026-12-16T12:00:00"})


def test_models_are_immutable_and_copy_their_inputs():
    source = {("a", "b"): -300}
    site = SitePlan("s", "US", (), source)
    source["b", "a"] = -1
    assert dict(site.measured_rssi_qdbm) == {("a", "b"): -300}
    with pytest.raises(TypeError):
        site.measured_rssi_qdbm["b", "a"] = -1
    with pytest.raises(FrozenInstanceError):
        site.region = "EU"
