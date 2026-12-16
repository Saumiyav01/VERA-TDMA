"""The RRM verifier: every rule is caught, and the cost is exact."""

import math
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vera_tdma.rrm import interference
from vera_tdma.rrm.channels import allowed_options, load_channel_table
from vera_tdma.rrm.interference import build_interference
from vera_tdma.rrm.model import AfcGrant, ChannelOption, Radio, RrmWeights, SitePlan
from vera_tdma.verify.rrm_verifier import verify_rrm_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
TICK = timedelta(microseconds=1)
US = load_channel_table("US")
FREE = RrmWeights(beta_milli={"2g4": 0, "5g": 0, "6g": 0}, lambda_v_milli=0)
thorough = settings(max_examples=200, deadline=None)


def radio(name="a", band="5g", eirp=72, **values):
    return Radio(f"{name}-{band}", name, band, eirp, **values)


def option(band, width, primary, punctured=(), mode=None):
    mode = mode or ("LPI" if band == "6g" else "NA")
    return next(
        o
        for o in US.options[band]
        if (o.width_mhz, o.primary, o.punctured, o.power_mode)
        == (width, primary, frozenset(punctured), mode)
    )


def verify(radios, options, weights=FREE, rssi=None, **site):
    """Verify a plan whose radios do not hear each other unless ``rssi`` says so."""
    quiet = {
        (u.radio_id, v.radio_id): -600
        for u in radios
        for v in radios
        if u is not v and u.band == v.band
    }
    plan = SitePlan("s", "US", tuple(radios), {**quiet, **(rssi or {})}, **site)
    assignment = {r.radio_id: o for r, o in zip(radios, options, strict=True) if o is not None}
    return verify_rrm_plan(plan, assignment, NOW, weights)


def codes(result):
    return [violation.code for violation in result.violations]


# --- Rules for one radio --------------------------------------------------


def test_a_legal_plan_passes():
    result = verify(
        [radio("a", "2g4"), radio("a", "5g"), radio("a", "6g")],
        [option("2g4", 20, 6), option("5g", 80, 36), option("6g", 160, 101)],
    )
    assert result.valid
    assert result.cost_milli == 0


def test_every_radio_needs_exactly_one_option_of_its_band():
    missing = verify([radio("a"), radio("b")], [option("5g", 20, 36), None])
    assert codes(missing) == ["MISSING_ASSIGNMENT"]
    assert missing.violations[0].radio_id == "b-5g"
    assert missing.cost_milli is None  # never a flattering partial cost

    wrong = verify([radio("a")], [option("6g", 20, 1)])
    assert codes(wrong) == ["WRONG_BAND"]
    assert wrong.cost_milli is None

    site = SitePlan("s", "US", (radio("a"),))
    extra = {"a-5g": option("5g", 20, 36), "ghost": option("5g", 20, 36)}
    assert codes(verify_rrm_plan(site, extra, NOW, FREE)) == ["UNKNOWN_RADIO"]


def forged(base, **changes):
    """An option that bypassed the constructor's own checks."""
    copy = replace(base)
    for name, value in changes.items():
        object.__setattr__(copy, name, value)
    return copy


@pytest.mark.parametrize(
    "bad",
    [
        forged(option("5g", 80, 36), primary=52),  # primary outside the block
        forged(option("5g", 80, 36), punctured=frozenset({36})),  # punctured primary
        ChannelOption("5g", 40, frozenset({40, 44}), 40),  # misaligned block
        ChannelOption("5g", 40, frozenset({36, 48}), 36),  # not contiguous
        ChannelOption("5g", 20, frozenset({38}), 38),  # no such channel
        ChannelOption("5g", 40, frozenset({36, 40}), 36, frozenset({40})),  # 40 MHz punctured
        ChannelOption("5g", 20, frozenset({52}), 52, dfs=False),  # hides its DFS duty
        ChannelOption("5g", 20, frozenset({36}), 36, power_mode="LPI"),
        ChannelOption("6g", 20, frozenset({1}), 1),  # no power mode
    ],
)
def test_options_that_do_not_exist_are_rejected(bad):
    result = verify([radio(band=bad.band, can_puncture=True)], [bad])
    assert codes(result) == ["INVALID_OPTION"]
    assert result.cost_milli is None


@pytest.mark.parametrize("values", [{"primary": 52}, {"punctured": frozenset({36})}])
def test_the_model_itself_rejects_a_bad_primary(values):
    with pytest.raises(ValueError, match="primary"):
        replace(option("5g", 80, 36), **values)


def test_puncturing_needs_a_capable_radio():
    punctured = option("5g", 80, 36, punctured=[48])
    assert codes(verify([radio()], [punctured])) == ["PUNCTURING_UNSUPPORTED"]
    assert verify([radio(can_puncture=True)], [punctured]).valid


def test_dfs_non_occupancy():
    def check(chosen, until, channel=60):
        return codes(
            verify([radio(can_puncture=True)], [chosen], dfs_non_occupancy_until={channel: until})
        )

    block = option("5g", 80, 52)
    assert check(block, NOW + TICK) == ["DFS_NON_OCCUPANCY"]
    assert check(block, NOW) == []  # over
    assert check(block, NOW + TICK, channel=100) == []
    # Puncturing the radar channel does not rescue the block (decision 001).
    assert check(option("5g", 80, 52, punctured=[60]), NOW + TICK) == ["DFS_NON_OCCUPANCY"]


def grant(channels, eirp=144, expires=NOW + TICK):
    return AfcGrant(frozenset(channels), eirp, expires)


@pytest.mark.parametrize(
    ("grants", "expected"),
    [
        ([grant({1, 5}, 100)], []),
        ([], ["AFC_NO_GRANT"]),
        ([grant({1}), grant({5})], ["AFC_NO_GRANT"]),
        ([grant({1, 5}, expires=NOW)], ["AFC_GRANT_EXPIRED"]),
        ([grant({1, 5}, 99)], ["AFC_EIRP_EXCEEDED"]),
        ([grant({1, 5}, 144, NOW), grant({1, 5}, 99)], ["AFC_EIRP_EXCEEDED"]),
        ([grant({1, 5}, 144, NOW), grant({1, 5, 9}, 100)], []),
    ],
)
def test_afc_rules(grants, expected):
    device = radio(band="6g", eirp=100, afc=tuple(grants))
    assert codes(verify([device], [option("6g", 40, 1, mode="SP")])) == expected


@pytest.mark.parametrize("channel", [97, 113, 185, 233])
def test_standard_power_outside_u_nii_5_and_7_is_caught(channel):
    attempt = ChannelOption("6g", 20, frozenset({channel}), channel, power_mode="SP")
    device = radio(band="6g", afc=(grant({channel}),))
    assert set(codes(verify([device], [attempt]))) == {"SP_NOT_PERMITTED", "INVALID_OPTION"}


@pytest.mark.parametrize(
    ("chosen", "cap_dbm"),
    [
        (option("2g4", 20, 1), 30),
        (option("5g", 80, 36), 30),
        (option("5g", 80, 52), 24),
        (option("5g", 160, 100), 24),
        (option("5g", 80, 149), 30),
        (option("5g", 160, 36), 24),  # reaches into U-NII-2A
        (option("6g", 20, 1), 18),
        (option("6g", 40, 1), 21),
        (option("6g", 80, 1), 24),
        (option("6g", 160, 1), 27),
        (option("6g", 320, 1), 30),
        (option("6g", 20, 1, mode="SP"), 36),
    ],
)
def test_eirp_caps_are_exact(chosen, cap_dbm):
    grants = (grant(range(1, 94, 4), 200),) if chosen.power_mode == "SP" else ()
    at_cap = radio(band=chosen.band, eirp=cap_dbm * 4, afc=grants)
    assert verify([at_cap], [chosen]).valid
    over = replace(at_cap, eirp_qdbm=cap_dbm * 4 + 1)
    assert codes(verify([over], [chosen])) == ["EIRP_OVER_CAP"]


def test_low_power_limits_follow_the_fcc_density_rule():
    """47 CFR 15.407(a)(5): 5 dBm/MHz and at most 30 dBm, on what is transmitted."""
    seen = set()
    for chosen in US.options["6g"]:
        if chosen.power_mode == "LPI":
            mhz = 20 * len(chosen.subchannels - chosen.punctured)
            exact = min(5 + 10 * math.log10(mhz), 30)
            assert US.max_eirp_qdbm(chosen) == math.floor(4 * exact)
            seen.add(mhz)
    assert seen == set(US.eirp_limits_qdbm["low_power_indoor"])


# --- Chassis isolation ----------------------------------------------------


def chassis(five, six, eirp=72):
    return verify([radio("a", "5g", eirp), radio("a", "6g", eirp)], [five, six])


def test_chassis_isolation_gap():
    low = option("6g", 80, 1)  # starts at 5945 MHz
    assert chassis(option("5g", 40, 100), low).valid  # ends at 5530 MHz, gap 415
    tight = chassis(option("5g", 20, 165), low)  # ends at 5835 MHz, gap 110
    assert codes(tight) == ["CHASSIS_ISOLATION"]
    assert tight.violations[0].details["gap_mhz"] == "110"
    # The same channels in two different chassis are fine.
    apart = verify([radio("a", "5g"), radio("b", "6g")], [option("5g", 20, 165), low])
    assert apart.valid


def test_reduced_tier_needs_both_radios_to_back_off():
    five, six = option("5g", 80, 132), option("6g", 80, 1)
    assert US.gap_mhz(five, six) == 215  # between 160 and 300 MHz
    # Both limits are 24 dBm here, less the 6 dB backoff.
    assert chassis(five, six, eirp=72).valid
    assert codes(chassis(five, six, eirp=73)) == ["CHASSIS_ISOLATION"] * 2
    one = verify([radio("a", "5g", 73), radio("a", "6g", 72)], [five, six])
    assert [v.radio_id for v in one.violations] == ["a-5g"]


def test_chassis_pair_without_a_rule_is_a_violation():
    twins = [replace(radio("a"), radio_id="x"), replace(radio("a"), radio_id="y")]
    plan = [option("5g", 20, 36), option("5g", 20, 165)]
    assert codes(verify(twins, plan)) == ["CHASSIS_ISOLATION"]


# --- Exact airtime loss ---------------------------------------------------


def loss(u_option, v_option, can_puncture=False, rssi=-100, duty=1000):
    """What ``u`` costs ``v``; ``v`` is too quiet to cost ``u`` anything."""
    u = radio("u", duty_cycle_milli=duty, can_puncture=True)
    v = radio("v", can_puncture=can_puncture)
    result = verify([u, v], [u_option, v_option], rssi={("u-5g", "v-5g"): rssi})
    assert result.radio_loss_milli["u-5g"] == 0
    assert result.cost_milli == result.radio_loss_milli["v-5g"]
    return result.cost_milli


@pytest.mark.parametrize(
    ("hit", "fixed", "puncturing"),
    [
        (option("5g", 20, 36), 4000, 4000),  # the primary: everything
        (option("5g", 20, 40), 3000, 1000),  # secondary 20: falls back to 20 MHz
        (option("5g", 20, 44), 2000, 1000),  # secondary 40: falls back to 40 MHz
        (option("5g", 40, 44), 2000, 2000),
        (option("5g", 40, 36), 4000 + 3000, 4000 + 1000),  # primary and secondary 20
        (option("5g", 80, 48), 4000 + 3000, 4000 + 3000),
        (option("5g", 80, 52), 0, 0),
    ],
)
def test_loss_of_an_80_mhz_radio_on_primary_36(hit, fixed, puncturing):
    victim = option("5g", 80, 36)
    assert loss(hit, victim) == fixed
    assert loss(hit, victim, can_puncture=True) == puncturing


def test_fallback_uses_real_blocks_only():
    victim = option("5g", 160, 44)
    assert loss(option("5g", 20, 52), victim) == 4000  # 36-48 stays clear: 80 MHz left
    assert loss(option("5g", 20, 36), victim) == 6000  # 44+48 stays clear: 40 MHz left
    assert loss(option("5g", 20, 48), victim) == 7000  # only the primary is left


def test_loss_depends_on_width_power_and_duty_cycle():
    # An 80 MHz transmission is detected at -76 dBm (-304) rather than -82 dBm.
    assert loss(option("5g", 80, 40), option("5g", 20, 36), rssi=-304) == 1000
    assert loss(option("5g", 80, 40), option("5g", 20, 36), rssi=-308) == 912
    assert loss(option("5g", 20, 36), option("5g", 20, 36), rssi=-308) == 1000
    assert loss(option("5g", 20, 36), option("5g", 20, 36), duty=250) == 250
    assert loss(option("5g", 20, 44), option("5g", 80, 36), rssi=-289) == 2 * 990


def test_punctured_channels_neither_cause_nor_suffer_interference():
    punctured = option("5g", 80, 40, punctured=[36])
    assert loss(punctured, option("5g", 20, 36)) == 0
    assert loss(option("5g", 20, 36), punctured, can_puncture=True) == 0
    # Three channels are in use, so three is all there is to lose.
    assert loss(option("5g", 20, 40), punctured, can_puncture=True) == 3000


# --- Reward, churn and fairness -------------------------------------------


def test_width_reward_and_churn():
    weights = RrmWeights({"2g4": 1, "5g": 10, "6g": 100}, lambda_v_milli=7)
    for width, doublings in ((20, 0), (40, 1), (80, 2), (160, 3), (320, 4)):
        result = verify([radio(band="6g")], [option("6g", width, 1)], weights)
        assert result.width_reward_milli == 100 * doublings
        assert result.cost_milli == -100 * doublings
    punctured = verify(
        [radio(can_puncture=True)], [option("5g", 80, 36, punctured=[48])], replace(weights, beta_milli={"2g4": 0, "5g": 1000, "6g": 0})
    )
    assert punctured.width_reward_milli == 1585  # 60 MHz in use, not 80
    live = option("5g", 80, 36)
    for chosen, churn in ((live, 0), (option("5g", 80, 40), 7), (option("5g", 80, 149), 7)):
        result = verify([radio(live_option=live)], [chosen], weights)
        assert (result.churn_milli, result.cost_milli) == (churn, churn - 20)
    assert verify([radio()], [live], weights).churn_milli == 0  # cold start


def test_fairness_limit():
    def check(limit):
        return verify(
            [radio("u"), radio("v")],
            [option("5g", 20, 36), option("5g", 80, 36)],
            replace(FREE, max_radio_loss_milli=limit),
            rssi={("u-5g", "v-5g"): -100},
        )

    assert check(None).valid
    assert check(4000).valid
    over = check(3999)
    assert codes(over) == ["RADIO_LOSS_EXCEEDED"]
    assert over.violations[0].radio_id == "v-5g"
    assert over.cost_milli == 4000


@pytest.mark.parametrize(
    "values",
    [
        {"beta_milli": {"5g": 1}},
        {"beta_milli": {"2g4": 0, "5g": -1, "6g": 0}},
        {"beta_milli": {"2g4": 0, "5g": 0.5, "6g": 0}},
        {"lambda_v_milli": -1},
        {"max_radio_loss_milli": -1},
    ],
)
def test_invalid_weights_are_rejected(values):
    with pytest.raises(ValueError):
        RrmWeights(**values)


def test_weights_round_trip():
    weights = RrmWeights(max_radio_loss_milli=5)
    assert RrmWeights.from_json(weights.to_json()) == weights


# --- Independence and fail-closed behaviour -------------------------------


def test_verifier_does_not_trust_the_distance_filter():
    places = {"u": (0.0, 0.0, 0), "v": (10.0, 0.0, 0)}
    site = SitePlan("s", "US", (radio("u"), radio("v")), ap_coordinates_m=places)
    plan = {"u-5g": option("5g", 20, 36), "v-5g": option("5g", 20, 36)}
    with patch.object(interference, "candidate_pairs", return_value=iter(())):
        assert not build_interference(site).weights
        assert verify_rrm_plan(site, plan, NOW, FREE).cost_milli == 2000


def test_site_that_cannot_be_evaluated_is_an_error():
    plan = {"a-5g": option("5g", 20, 36), "b-5g": option("5g", 20, 36)}
    blind = SitePlan("s", "US", (radio("a"), radio("b")))
    with pytest.raises(ValueError, match="neither"):
        verify_rrm_plan(blind, plan, NOW, FREE)
    for bad in (replace(blind, region="XX"), replace(blind, sku="none")):
        with pytest.raises(ValueError, match="no .* table"):
            verify_rrm_plan(bad, plan, NOW, FREE)
    with pytest.raises(ValueError, match="UTC"):
        verify_rrm_plan(blind, plan, NOW.replace(tzinfo=None), FREE)


# --- Properties -----------------------------------------------------------


def brute_force_cost(site, plan, weights):
    """The cost written out channel by channel, without the verifier's helpers."""
    graph = build_interference(site)
    total = 0
    for v in site.radios:
        mine = plan[v.radio_id]
        total -= round(
            weights.beta_milli[v.band] * math.log2(len(mine.subchannels) - len(mine.punctured))
        )
        if v.live_option is not None and v.live_option != mine:
            total += weights.lambda_v_milli
        in_use = [s for s in mine.subchannels if s not in mine.punctured]
        for u in site.radios:
            if u.band != v.band or u is v:
                continue
            theirs = plan[u.radio_id]
            on_air = [s for s in theirs.subchannels if s not in theirs.punctured]
            if mine.primary in on_air:
                per_channel = graph.primary_milli(u.radio_id, v.radio_id, theirs.width_mhz)
                total += len(in_use) * per_channel
            hits = [s for s in in_use if s in on_air and s != mine.primary]
            lost = 0
            if hits and v.can_puncture:
                lost = len(hits)
            elif hits:
                lost = len(in_use) - max(
                    o.width_mhz // 20
                    for o in US.options[v.band]
                    if o.primary == mine.primary
                    and not o.punctured
                    and all(s in in_use and s not in hits for s in o.subchannels)
                )
            total += lost * graph.secondary_milli(u.radio_id, v.radio_id)
    return total


@st.composite
def legal_plans(draw, code=None):
    """A small crowded site with a plan that breaks no rule.

    The first radio is always one to which the rule ``code`` applies.
    """
    radios, rssi, plan = [], {}, {}
    for i in range(draw(st.integers(1, 5))):
        rule = code if i == 0 else None
        standard_power = rule is not None and rule.startswith("AFC")
        punctured = rule == "PUNCTURING_UNSUPPORTED"
        bands = ["2g4", "5g", "5g", "6g"]
        if standard_power:
            bands = ["6g"]
        elif rule == "DFS_NON_OCCUPANCY":
            bands = ["5g"]
        elif punctured:
            bands = ["5g", "6g"]
        device = radio(
            f"ap{i}",
            draw(st.sampled_from(bands)),
            draw(st.integers(40, 72)),
            can_puncture=punctured or draw(st.booleans()),
            duty_cycle_milli=draw(st.integers(0, 1000)),
            afc=(grant(range(1, 94, 4)),) if standard_power or draw(st.booleans()) else (),
        )
        choices = allowed_options(device, SitePlan("s", "US", (device,)), NOW)
        # Only the low end of each band, so that radios really collide.
        choices = [
            o
            for o in choices
            if min(o.subchannels) <= 52
            and (o.power_mode == "SP" or not standard_power)
            and (o.punctured or not punctured)
        ]
        plan[device.radio_id] = draw(st.sampled_from(choices))
        live = draw(st.none() | st.just(plan[device.radio_id]) | st.sampled_from(choices))
        radios.append(replace(device, live_option=live))
    for u in radios:
        for v in radios:
            if u is not v and u.band == v.band:
                rssi[u.radio_id, v.radio_id] = draw(st.integers(-372, -240))
    return SitePlan("s", "US", tuple(radios), rssi), plan


@thorough
@given(legal_plans())
def test_legal_plans_pass_with_the_brute_force_cost(case):
    site, plan = case
    weights = RrmWeights({"2g4": 3, "5g": 50, "6g": 70}, lambda_v_milli=11)
    result = verify_rrm_plan(site, plan, NOW, weights)
    assert result.valid
    assert result.cost_milli == brute_force_cost(site, plan, weights)


def break_rule(code, radio, chosen):
    """Return ``(radio, option, site changes)`` that break ``code``."""
    if code == "MISSING_ASSIGNMENT":
        return radio, None, {}
    if code == "WRONG_BAND":
        other = option("2g4", 20, 1) if radio.band == "5g" else option("5g", 20, 36)
        return radio, other, {}
    if code == "INVALID_OPTION":
        return radio, forged(chosen, primary=999), {}
    if code == "EIRP_OVER_CAP":
        return replace(radio, eirp_qdbm=US.max_eirp_qdbm(chosen) + 1), chosen, {}
    if code == "PUNCTURING_UNSUPPORTED":
        return replace(radio, can_puncture=False), chosen, {}
    if code == "DFS_NON_OCCUPANCY":
        until = {max(chosen.subchannels): NOW + TICK}
        return radio, chosen, {"dfs_non_occupancy_until": until}
    if code == "AFC_NO_GRANT":
        return replace(radio, afc=()), chosen, {}
    if code == "AFC_GRANT_EXPIRED":
        expired = tuple(replace(g, expires_at=NOW) for g in radio.afc)
        return replace(radio, afc=expired), chosen, {}
    if code == "AFC_EIRP_EXCEEDED":
        weaker = tuple(replace(g, max_eirp_qdbm=radio.eirp_qdbm - 1) for g in radio.afc)
        return replace(radio, afc=weaker), chosen, {}
    raise AssertionError(code)


@pytest.mark.parametrize(
    "code",
    [
        "MISSING_ASSIGNMENT",
        "WRONG_BAND",
        "INVALID_OPTION",
        "EIRP_OVER_CAP",
        "PUNCTURING_UNSUPPORTED",
        "DFS_NON_OCCUPANCY",
        "AFC_NO_GRANT",
        "AFC_GRANT_EXPIRED",
        "AFC_EIRP_EXCEEDED",
    ],
)
def test_one_broken_rule_anywhere_is_caught(code):
    @thorough
    @given(legal_plans(code))
    def check(case):
        site, plan = case
        victim = site.radios[0]
        changed, chosen, extra = break_rule(code, victim, plan[victim.radio_id])
        radios = tuple(changed if r is victim else r for r in site.radios)
        plan = {k: o for k, o in {**plan, victim.radio_id: chosen}.items() if o is not None}
        result = verify_rrm_plan(replace(site, radios=radios, **extra), plan, NOW, FREE)
        assert not result.valid
        assert (code, victim.radio_id) in {(v.code, v.radio_id) for v in result.violations}

    check()


@pytest.mark.parametrize("bands", [("5g",), ("2g4", "5g", "6g")])
@pytest.mark.parametrize("family", generators.FAMILIES)
def test_generated_live_plans_are_legal(family, bands):
    site = generators.generate_site(family, 40, 3, bands)
    live = {r.radio_id: r.live_option for r in site.radios}
    result = verify_rrm_plan(site, live, NOW, RrmWeights())
    assert result.violations == ()
    assert result.churn_milli == 0
